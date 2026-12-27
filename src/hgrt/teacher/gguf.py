"""GGUF weight source of the teacher prefill: the file is mmapped, a layer's tensors are read (staged) as raw quantised
bytes and dequantised with torch ops on the compute device, once per layer and pack.

llama.cpp's converter (conversion/qwen.py: Qwen3NextModel, _LinearAttentionVReorderBase, Qwen2MoeModel) changes the
HF tensors; this source undoes it, so the engine sees HF semantics:
  * norm weights are stored as 1 + w (not the GDN output norm);  ssm_a = -exp(A_log);  conv1d squeezed;
  * the GDN value heads are reordered from grouped to tiled order (v part of in_proj_qkv / conv1d, in_proj_z / a / b
    rows, A_log, dt_bias, out_proj columns): inverted here;
  * experts.gate_up_proj is split into ffn_gate_exps / ffn_up_exps: joined here.

  python -m hgrt.teacher.gguf --check FILE     every tensor the engine needs exists with the shape the config implies,
                                               every quantisation type is supported, unused tensors are listed.
Block formats (ggml-quants.c): Q4_0, Q8_0, Q4_K, Q5_K, Q6_K, F32, F16, BF16."""
import mmap
import struct
import sys

import numpy as np
import torch

from .weights import F32

TYPES = {0: ("F32", 1, 4), 1: ("F16", 1, 2), 2: ("Q4_0", 32, 18), 8: ("Q8_0", 32, 34), 12: ("Q4_K", 256, 144),
         13: ("Q5_K", 256, 176), 14: ("Q6_K", 256, 210), 30: ("BF16", 1, 2)}          # name, weights, bytes per block
LAYER = dict(ln1="attn_norm", ln2="post_attention_norm", q="attn_q", k="attn_k", v="attn_v", o="attn_output",
             qn="attn_q_norm", kn="attn_k_norm", qkv="attn_qkv", z="attn_gate", b="ssm_beta", a="ssm_alpha",
             conv="ssm_conv1d", negA="ssm_a", dt_bias="ssm_dt.bias", gn="ssm_norm", out="ssm_out", router="ffn_gate_inp",
             g_e="ffn_gate_exps", u_e="ffn_up_exps", down="ffn_down_exps", sh_gate="ffn_gate_shexp",
             sh_up="ffn_up_shexp", sh_down="ffn_down_shexp", sh_g="ffn_gate_inp_shexp")
ATTN = ("q", "k", "v", "o", "qn", "kn")
GDN = ("qkv", "z", "b", "a", "conv", "negA", "dt_bias", "gn", "out")


def _f16(b):
    return b.contiguous().view(torch.float16).float()


def _scale_min_k4(sc):
    """sc (n, 12) u8 -> scales, mins (n, 8) of a Q4_K / Q5_K block (get_scale_min_k4)."""
    lo, hi = sc[:, :4], sc[:, 4:8]
    s = torch.cat([lo & 63, (sc[:, 8:] & 15) | ((lo >> 6) << 4)], 1)
    m = torch.cat([hi & 63, (sc[:, 8:] >> 4) | ((hi >> 6) << 4)], 1)
    return s.float(), m.float()


def dequant(raw, tname, n):
    """raw (bytes,) u8 on any device -> (n,) fp32 weights."""
    if tname == "F32":
        return raw.view(torch.float32)[:n].clone()
    if tname == "F16":
        return _f16(raw)[:n]
    if tname == "BF16":
        return raw.view(torch.bfloat16)[:n].float()
    _, bw, bb = next(t for t in TYPES.values() if t[0] == tname)
    b = raw.view(-1, bb)
    nb = b.shape[0]
    if tname == "Q8_0":
        return (_f16(b[:, :2]) * b[:, 2:].contiguous().view(torch.int8).float()).reshape(-1)[:n]
    if tname == "Q4_0":
        q = torch.cat([b[:, 2:] & 15, b[:, 2:] >> 4], 1).float() - 8
        return (_f16(b[:, :2]) * q).reshape(-1)[:n]
    if tname in ("Q4_K", "Q5_K"):
        d, dmin = _f16(b[:, 0:2]), _f16(b[:, 2:4])
        s, m = _scale_min_k4(b[:, 4:16])
        if tname == "Q4_K":
            qs = b[:, 16:144].view(nb, 4, 32)
            q = torch.stack([qs & 15, qs >> 4], 2)                                    # (nb, 4, 2, 32)
        else:
            qh, qs = b[:, 16:48], b[:, 48:176].view(nb, 4, 32)
            sh = torch.arange(8, device=b.device, dtype=torch.uint8).view(1, 4, 2, 1)
            q = torch.stack([qs & 15, qs >> 4], 2) + (((qh[:, None, None, :] >> sh) & 1) << 4)
        y = (d * s).view(nb, 8, 1) * q.reshape(nb, 8, 32).float() - (dmin * m).view(nb, 8, 1)
        return y.reshape(-1)[:n]
    if tname == "Q6_K":
        ql, qh = b[:, :128].view(nb, 2, 64), b[:, 128:192].view(nb, 2, 32)
        sc = b[:, 192:208].contiguous().view(torch.int8).float()
        d = _f16(b[:, 208:210])
        lo = torch.stack([ql[:, :, :32] & 15, ql[:, :, 32:] & 15, ql[:, :, :32] >> 4, ql[:, :, 32:] >> 4], 2)   # (nb, 2, 4, 32)
        hi = torch.stack([(qh >> s_) & 3 for s_ in (0, 2, 4, 6)], 2)
        q = (lo | (hi << 4)).to(torch.int16).float() - 32                                # (nb, 2, 4, 32)
        y = (d * sc).view(nb, 2, 4, 2, 1) * q.view(nb, 2, 4, 2, 16)
        return y.reshape(-1)[:n]
    raise ValueError(f"GGUF tensor type {tname}: not supported")


class GGUFFile:
    def __init__(self, path):
        self.f = open(path, "rb")
        self.mm = mmap.mmap(self.f.fileno(), 0, access=mmap.ACCESS_READ)
        self.o = 0
        magic, ver, nt, nkv = self._u("<4sIQQ")
        assert magic == b"GGUF" and ver in (2, 3), (magic, ver)
        self.meta = {}
        for _ in range(nkv):
            k = self._str()
            self.meta[k] = self._val(self._u("<I")[0])
        self.t = {}
        for _ in range(nt):
            name = self._str()
            nd = self._u("<I")[0]
            dims = self._u(f"<{nd}Q")
            ty, off = self._u("<IQ")
            self.t[name] = (tuple(reversed(dims)), ty, off)                          # torch shape
        al = int(self.meta.get("general.alignment", 32))
        self.base = (self.o + al - 1) // al * al

    def _u(self, fmt):
        v = struct.unpack_from(fmt, self.mm, self.o)
        self.o += struct.calcsize(fmt)
        return v

    def _str(self):
        n = self._u("<Q")[0]
        s = self.mm[self.o:self.o + n]
        self.o += n
        return s.decode("utf-8", "replace")

    def _val(self, ty):
        fm = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d"}
        if ty in fm:
            return self._u(fm[ty])[0]
        if ty == 8:
            return self._str()
        if ty == 9:
            et, n = self._u("<IQ")
            if et in fm:                                                             # skip numeric arrays fast
                sz = struct.calcsize(fm[et])
                self.o += sz * n
                return ("array", et, n)
            return [self._val(et) for _ in range(n)]
        raise ValueError(f"GGUF value type {ty}")

    def nbytes(self, name):
        shape, ty, _ = self.t[name]
        _, bw, bb = TYPES[ty]
        return -(-int(np.prod(shape)) // bw) * bb

    def raw(self, name):
        """(u8 host tensor copy of the tensor's bytes, type name, shape)."""
        shape, ty, off = self.t[name]
        a = self.base + off
        buf = torch.frombuffer(bytearray(self.mm[a:a + self.nbytes(name)]), dtype=torch.uint8)
        return buf, TYPES[ty][0], shape


def _untile(t, dim, nk, r, hd):
    """inverse of the converter's _reorder_v_heads: tiled (r, nk, hd) -> grouped (nk, r, hd) along dim."""
    sh = list(t.shape)
    t = t.reshape(sh[:dim] + [r, nk, hd] + sh[dim + 1:]).transpose(dim, dim + 1)
    return t.reshape(sh)


class GGUFWeights:
    def __init__(self, path, cfg, pin=True):
        """cfg: weights.text_config(...) of the model's HF config (the GGUF metadata is not used for the structure)."""
        self.g, self.cfg, self.L, self.pin = GGUFFile(path), cfg, cfg["L"], pin and torch.cuda.is_available()

    def _names(self, i):
        keys = ("ln1", "ln2") + (ATTN if self.cfg["types"][i] == "full_attention" else GDN) + \
            ("router", "g_e", "u_e", "down", "sh_gate", "sh_up", "sh_down", "sh_g")
        return {k: f"blk.{i}.{LAYER[k]}" + ("" if k in ("dt_bias", "negA") else ".weight") for k in keys}

    def stage(self, i):
        out = {}
        for k, name in self._names(i).items():
            buf, ty, shape = self.g.raw(name)
            out[k] = (buf.pin_memory() if self.pin else buf, ty, shape)
        return out

    def _get(self, st, device):
        buf, ty, shape = st
        return dequant(buf.to(device, non_blocking=True), ty, int(np.prod(shape))).view(shape)

    def materialize(self, staged, device, cdt):
        c = self.cfg
        nk, r, dk, dv = c["nk"], c["nv"] // c["nk"], c["dk"], c["dv"]
        kd2 = 2 * nk * dk
        W = {}
        for k, st in staged.items():
            if k in ("g_e", "u_e"):
                continue
            t = self._get(st, device)
            if r > 1:                                        # tiled -> grouped value heads (see the header)
                if k in ("qkv", "conv"):
                    t = torch.cat([t[:kd2], _untile(t[kd2:], 0, nk, r, dv)])
                elif k == "z":
                    t = _untile(t, 0, nk, r, dv)
                elif k in ("a", "b"):
                    t = _untile(t, 0, nk, r, 1)
                elif k in ("negA", "dt_bias"):
                    t = _untile(t.reshape(-1, 1), 0, nk, r, 1).reshape(-1)
                elif k == "out":
                    t = _untile(t, 1, nk, r, dv)
            if k == "gn":
                t = t.reshape(-1)
            W[k] = t if (k in F32 or k in ("negA", "dt_bias")) else t.to(cdt)
        E, I, H = staged["g_e"][2]
        gu = torch.empty(E, 2 * I, H, dtype=cdt, device=device)             # joined without a second copy
        for j, k in enumerate(("g_e", "u_e")):
            for e0 in range(0, E, 32):                                      # fp32 temporaries of 32 experts
                buf, ty, _ = staged[k]
                per = self.g.nbytes(self._names(0)[k]) // E
                part = dequant(buf[e0 * per:(e0 + 32) * per].to(device, non_blocking=True), ty, min(32, E - e0) * I * H)
                gu[e0:e0 + 32, j * I:(j + 1) * I] = part.view(-1, I, H).to(cdt)
        W["gu"] = gu
        return W

    def _full(self, name, device, cdt, rows=None):
        buf, ty, shape = self.g.raw(name)
        return dequant(buf.to(device), ty, int(np.prod(shape))).view(shape).to(cdt)

    def embed(self, ids, device, cdt):
        if not hasattr(self, "_emb"):                        # (V, H) in the compute dtype on the host: 1 GB for the 35B
            self._emb = self._full("token_embd.weight", "cpu", cdt)
        return self._emb[ids.cpu()].to(device)

    def final_norm(self, device):
        return self._full("output_norm.weight", device, torch.float32)             # stored as 1 + w

    def lm_head(self, device, cdt):
        return self._full("output.weight", device, cdt)

    def check(self, out=print):
        """shapes of every tensor the engine reads against the config; returns the number of problems."""
        c, g, bad, used = self.cfg, self.g, 0, set()
        H, D, I, E = c["H"], c["hd"], None, c["E"]
        cd = 2 * c["nk"] * c["dk"] + c["nv"] * c["dv"]
        want = dict(ln1=(H,), ln2=(H,), q=(c["Hq"] * 2 * D, H), k=(c["Hkv"] * D, H), v=(c["Hkv"] * D, H), o=(H, c["Hq"] * D),
                    qn=(D,), kn=(D,), qkv=(cd, H), z=(c["nv"] * c["dv"], H), b=(c["nv"], H), a=(c["nv"], H),
                    negA=(c["nv"],), dt_bias=(c["nv"],), gn=(c["dv"],), out=(H, c["nv"] * c["dv"]), router=(E, H), sh_g=(1, H))
        types = {}
        for i in range(self.L):
            for k, name in self._names(i).items():
                if name not in g.t:
                    out(f"MISSING {name} ({k})")
                    bad += 1
                    continue
                used.add(name)
                shape, ty, _ = g.t[name]
                types[TYPES.get(ty, (f"type{ty}",))[0]] = types.get(TYPES.get(ty, (f"type{ty}",))[0], 0) + 1
                if ty not in TYPES:
                    out(f"UNSUPPORTED type {ty} of {name}")
                    bad += 1
                w = want.get(k)
                if k == "conv":
                    ok = shape[0] == cd and len(shape) == 2
                elif k in ("g_e", "u_e"):
                    ok = len(shape) == 3 and shape[0] == E and shape[2] == H
                elif k == "down":
                    ok = len(shape) == 3 and shape[0] == E and shape[1] == H
                elif k in ("sh_gate", "sh_up"):
                    ok = len(shape) == 2 and shape[1] == H
                elif k == "sh_down":
                    ok = len(shape) == 2 and shape[0] == H
                else:
                    ok = tuple(s for s in shape if s != 1) == tuple(s for s in w if s != 1)
                if not ok:
                    out(f"SHAPE {name}: {shape}, expected {w or k}")
                    bad += 1
        for name in ("token_embd.weight", "output_norm.weight", "output.weight"):
            if name not in g.t:
                out(f"MISSING {name}")
                bad += 1
            used.add(name)
        rest = sorted(set(g.t) - used)
        out(f"{len(g.t)} tensors, {len(used)} used, types {types}, {bad} problems; unused: {len(rest)} "
            f"(e.g. {rest[:12]})")
        return bad


if __name__ == "__main__":
    import json
    from .weights import text_config
    if len(sys.argv) < 4 or sys.argv[1] != "--check":
        sys.exit("usage: python -m hgrt.teacher.gguf --check FILE.gguf CONFIG.json")
    sys.exit(1 if GGUFWeights(sys.argv[2], text_config(json.load(open(sys.argv[3]))), pin=False).check() else 0)
