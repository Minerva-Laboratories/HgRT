"""GGUF (llama.cpp) checkpoints -> HF-named tensors for runner.load_w8. Reader and the inverse of llama.cpp's Qwen3.5
conversion adapted from HgRT's teacher (hgrt/teacher/gguf.py, same author): norms stored as 1 + w; ssm_a = -exp(A_log);
conv1d squeezed; GDN value heads reordered grouped -> tiled (inverted here).
Q8_0 linears are yielded as 8-bit codes + fp32 scales per 32 (keep8) or dequantized exactly to bf16 (the values
code * fp16 scale are representable in bf16 only to bf16 precision: the dequant path rounds them once; keep8 is exact)."""
import mmap, re, struct
import numpy as np
import torch

TYPES = {0: ("F32", 1, 4), 1: ("F16", 1, 2), 8: ("Q8_0", 32, 34), 30: ("BF16", 1, 2)}


class _HTTPBytes:
    """Read-only byte source over HTTP range requests (model served from the laptop over the LAN). Every byte is
    fetched once into process memory by get(); nothing is mmapped, so no lazy reads during inference."""

    def __init__(self, url, head=64 << 20):
        import urllib.request
        self.url, self.req = url, urllib.request
        self.buf = self._range(0, head)

    def _range(self, a, n):
        r = self.req.Request(self.url, headers={"Range": f"bytes={a}-{a + n - 1}"})
        with self.req.urlopen(r, timeout=600) as f:
            out = bytearray()
            while len(out) < n:
                c = f.read(min(64 << 20, n - len(out)))
                if not c:
                    break
                out += c
        assert len(out) == n, (a, n, len(out))
        return out

    def __getitem__(self, sl):                       # header parsing: slices inside the prefetched head
        assert sl.stop <= len(self.buf), "GGUF header larger than the prefetched head"
        return bytes(self.buf[sl])

    def read(self, a, n):
        return self._range(a, n)


class _PartsBytes:
    """One GGUF stored as byte-range parts (gguf_parts.json): {"name", "size", "sha256", "parts": [{"path" | "url",
    "start", "end", "sha256"}]}. Local parts are mmapped; an HTTP part is streamed once, strictly in ascending order
    (tensors are read in offset order), with its sha256 computed over every byte (gaps included) and checked at close()
    against the part's recorded sha256: a mismatch or a short read fails the load. Nothing is cached on disk."""

    def __init__(self, spec):
        import hashlib, json
        self.spec = json.load(open(spec))
        self.parts = []
        for pt in self.spec["parts"]:
            if "path" in pt:
                f = open(pt["path"], "rb")
                mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
                assert len(mm) == pt["end"] - pt["start"], (pt["path"], len(mm))
                self.parts.append(dict(pt, f=f, mm=mm))
            else:
                self.parts.append(dict(pt, pos=pt["start"], resp=None, h=hashlib.sha256()))
        assert self.parts[0]["start"] == 0 and self.parts[-1]["end"] == self.spec["size"]
        assert all(a["end"] == b["start"] for a, b in zip(self.parts, self.parts[1:]))
        self.buf = self.read(0, min(64 << 20, self.parts[0]["end"]))

    def __getitem__(self, sl):
        assert sl.stop <= len(self.buf), "GGUF header larger than the prefetched head"
        return bytes(self.buf[sl])

    def _http(self, pt, a, n):
        import urllib.request
        if pt["resp"] is None:
            r = urllib.request.Request(pt["url"], headers={"Range": f"bytes={pt['pos']}-{pt['end'] - 1}"})
            pt["resp"] = urllib.request.urlopen(r, timeout=600)
        assert a >= pt["pos"], f"HTTP part read out of order ({a} < {pt['pos']})"
        while pt["pos"] < a:                                        # skip (and hash) the gap
            c = pt["resp"].read(min(64 << 20, a - pt["pos"]))
            assert c, "HTTP part ended early"
            pt["h"].update(c); pt["pos"] += len(c)
        out = bytearray()
        while len(out) < n:
            c = pt["resp"].read(min(64 << 20, n - len(out)))
            assert c, "HTTP part ended early"
            out += c
        pt["h"].update(out); pt["pos"] += n
        return out

    def read(self, a, n):
        out = bytearray()
        for pt in self.parts:
            lo, hi = max(a, pt["start"]), min(a + n, pt["end"])
            if lo >= hi:
                continue
            if "mm" in pt:
                out += pt["mm"][lo - pt["start"]:hi - pt["start"]]
            else:
                out += self._http(pt, lo, hi - lo)
        assert len(out) == n, (a, n, len(out))
        return out

    def close(self):
        """finish every HTTP part to its end and check its sha256 (loud on mismatch)."""
        for pt in self.parts:
            if "url" in pt:
                if pt["pos"] < pt["end"]:
                    self._http(pt, pt["end"], 0)
                got = pt["h"].hexdigest()
                assert got == pt["sha256"], f"HTTP part sha256 mismatch: {got} != {pt['sha256']}"


class GGUFFile:
    def __init__(self, path):
        if path.endswith(".json"):
            self.mm = _PartsBytes(path)
        elif path.startswith("http://"):
            self.mm = _HTTPBytes(path)
        else:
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
            self.t[name] = (tuple(reversed(dims)), ty, off)
        al = int(self.meta.get("general.alignment", 32))
        self.base = (self.o + al - 1) // al * al

    def _u(self, fmt):
        v = struct.unpack_from(fmt, self.mm.buf if isinstance(self.mm, (_HTTPBytes, _PartsBytes)) else self.mm, self.o)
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
            if et in fm:
                self.o += struct.calcsize(fm[et]) * n
                return ("array", et, n)
            return [self._val(et) for _ in range(n)]
        raise ValueError(ty)

    def get(self, name, device):
        """-> ('Q8_0', codes int8 (N, K), scale fp32 (N, K/32)) or ('F', fp32 tensor)."""
        shape, ty, off = self.t[name]
        assert ty in TYPES, (name, ty)
        tn, bw, bb = TYPES[ty]
        n = int(np.prod(shape))
        a = self.base + off
        nb = -(-n // bw) * bb
        data = self.mm.read(a, nb) if isinstance(self.mm, (_HTTPBytes, _PartsBytes)) else bytearray(self.mm[a:a + nb])
        raw = torch.frombuffer(data, dtype=torch.uint8).to(device)
        if tn == "Q8_0":
            b = raw.view(-1, 34)
            sc = b[:, :2].contiguous().view(torch.float16).float().view(*shape[:-1], shape[-1] // 32)
            codes = b[:, 2:].contiguous().view(torch.int8).view(shape)
            return "Q8_0", codes, sc
        if tn == "F32":
            return "F", raw.view(torch.float32)[:n].view(shape).clone()
        if tn == "F16":
            return "F", raw.view(torch.float16)[:n].float().view(shape)
        return "F", raw.view(torch.bfloat16)[:n].float().view(shape)


def _untile(t, dim, nk, r, hd):
    """inverse of the converter's _reorder_v_heads: tiled (r, nk, hd) -> grouped (nk, r, hd) along dim."""
    sh = list(t.shape)
    t = t.reshape(sh[:dim] + [r, nk, hd] + sh[dim + 1:]).transpose(dim, dim + 1)
    return t.reshape(sh).contiguous()


ATTN = {"attn_q": "self_attn.q_proj", "attn_k": "self_attn.k_proj", "attn_v": "self_attn.v_proj",
        "attn_output": "self_attn.o_proj", "attn_q_norm": "self_attn.q_norm", "attn_k_norm": "self_attn.k_norm"}
GDN = {"attn_qkv": "linear_attn.in_proj_qkv", "attn_gate": "linear_attn.in_proj_z", "ssm_beta": "linear_attn.in_proj_b",
       "ssm_alpha": "linear_attn.in_proj_a", "ssm_conv1d": "linear_attn.conv1d", "ssm_out": "linear_attn.out_proj",
       "ssm_norm": "linear_attn.norm", "ssm_a": "linear_attn.A_log", "ssm_dt": "linear_attn.dt_bias"}
COMMON = {"attn_norm": "input_layernorm", "post_attention_norm": "post_attention_layernorm",
          "ffn_norm": "post_attention_layernorm",                                    # llama / mistral naming
          "ffn_gate": "mlp.gate_proj", "ffn_up": "mlp.up_proj", "ffn_down": "mlp.down_proj",
          # Qwen3.5 MoE (qwen35moe): router, shared expert and its sigmoid gate; stacked experts are handled in tensors()
          "ffn_gate_inp": "mlp.gate", "ffn_gate_inp_shexp": "mlp.shared_expert_gate", "ffn_gate_shexp":
          "mlp.shared_expert.gate_proj", "ffn_up_shexp": "mlp.shared_expert.up_proj", "ffn_down_shexp":
          "mlp.shared_expert.down_proj"}
EXPS = {"ffn_gate_exps", "ffn_up_exps", "ffn_down_exps"}
PLUS1 = {"attn_norm", "post_attention_norm", "attn_q_norm", "attn_k_norm"}      # stored as 1 + w (Qwen3.5 family)


def tensors(path, cfg, device, keep8, prefix="model.language_model.", only=None):
    """Yields (HF key, tensor). keep8: Q8_0 linears as '<base>.codes' (uint8 view) + '<base>.scale' (fp32, per 32).
    only: regex on GGUF tensor names (checks/tools): other tensors are not read, and the HTTP-part hash is not checked."""
    g = GGUFFile(path)
    tc = getattr(cfg, "text_config", cfg)
    qwen35 = getattr(tc, "model_type", "").startswith("qwen3_5")
    nk = getattr(tc, "linear_num_key_heads", 1); nv = getattr(tc, "linear_num_value_heads", 1)
    dk = getattr(tc, "linear_key_head_dim", 0); dv = getattr(tc, "linear_value_head_dim", 0)
    r = nv // nk if qwen35 else 1
    arch = g.meta.get("general.architecture", "")
    # llama.cpp's LlamaModel converter (llama, mistral, mistral3) permutes q/k rows to the interleaved RoPE layout:
    # w.view(H, 2, hd/2, K).transpose(1, 2); invert it to HF's rotate_half layout
    unperm = arch in ("llama", "mistral", "mistral3")
    hq, hk = getattr(tc, "num_attention_heads", 0), getattr(tc, "num_key_value_heads", 0)

    def unpermute(t, nh):
        sh = t.shape
        return t.reshape(nh, sh[0] // nh // 2, 2, *sh[1:]).transpose(1, 2).reshape(sh).contiguous()
    pend = {}                                     # MoE: gate experts wait for up experts (stored gate|up, like HF)
    for name in sorted(g.t, key=lambda n: g.t[n][2]):          # offset order: parts streamed sequentially
        if only is not None and not re.search(only, name):
            continue
        m = re.match(r"blk\.(\d+)\.([a-z_0-9]+)(?:\.(weight|bias))?$", name)
        if m and m.group(2) in EXPS:
            i, part = int(m.group(1)), m.group(2)
            v = g.get(name, device)
            assert v[0] == "Q8_0" and keep8, (name, v[0])
            base = f"{prefix}layers.{i}.mlp.experts."
            if part == "ffn_down_exps":
                yield base + "dn_codes", v[1].view(torch.uint8)
                yield base + "dn_scale", v[2].half().contiguous()          # Q8_0 scales are fp16: exact
                continue
            pend[(i, part)] = v
            if (i, "ffn_gate_exps") in pend and (i, "ffn_up_exps") in pend:
                ga, up = pend.pop((i, "ffn_gate_exps")), pend.pop((i, "ffn_up_exps"))
                yield base + "gu_codes", torch.cat([ga[1], up[1]], 1).view(torch.uint8)
                yield base + "gu_scale", torch.cat([ga[2], up[2]], 1).half().contiguous()
                del ga, up
            continue
        if m:
            i, part, wb = int(m.group(1)), m.group(2), m.group(3) or "weight"
            hf = ATTN.get(part) or GDN.get(part) or COMMON.get(part)
            if hf is None:
                raise KeyError(f"unmapped GGUF tensor {name}")
            key = f"{prefix}layers.{i}.{hf}" + ("" if part in ("ssm_a", "ssm_dt") else "." + wb)
        else:
            key = {"token_embd.weight": prefix + "embed_tokens.weight", "output_norm.weight": prefix + "norm.weight",
                   "output.weight": "lm_head.weight"}.get(name)
            if key is None:
                raise KeyError(f"unmapped GGUF tensor {name}")
            part = name.split(".")[0]
        v = g.get(name, device)

        def fix(t, dim_rows=True):          # value-head reorder on the row (or, for out_proj, column) axis
            if unperm and part in ("attn_q", "attn_k"):
                return unpermute(t, hq if part == "attn_q" else hk)
            if r <= 1:
                return t
            kd2 = 2 * nk * dk
            if part in ("attn_qkv", "ssm_conv1d"):
                return torch.cat([t[:kd2], _untile(t[kd2:], 0, nk, r, dv)])
            if part == "attn_gate":
                return _untile(t, 0, nk, r, dv)
            if part in ("ssm_alpha", "ssm_beta"):
                return _untile(t, 0, nk, r, 1)
            if part in ("ssm_a", "ssm_dt"):
                return _untile(t.reshape(-1, 1), 0, nk, r, 1).reshape(-1)
            if part == "ssm_out":
                return _untile(t, 1, nk, r, dv if dim_rows else dv // 32)
            return t

        if v[0] == "Q8_0":
            _, codes, sc = v
            codes, sc = fix(codes), fix(sc, dim_rows=False)
            base = key[: -len(".weight")]
            if keep8 and m is not None:          # block Linears only; embeddings and lm_head dequantized to bf16 (one rounding)
                yield base + ".codes", codes.view(torch.uint8)
                yield base + ".scale", sc.contiguous()
            else:
                w = (codes.float().view(*sc.shape, 32) * sc[..., None]).view(codes.shape)
                yield key, w.to(torch.bfloat16)
            continue
        t = fix(v[1])
        if qwen35 and part in PLUS1 or part == "output_norm" and qwen35:
            t = t - 1.0
        if part == "ssm_a":
            t = torch.log(-t)
        if part == "ssm_conv1d":
            t = t.unsqueeze(1)                                   # HF Conv1d weight (C, 1, K)
        if part == "ffn_gate_inp_shexp":
            t = t.reshape(1, -1)                                 # HF Linear(H, 1) weight
        yield key, t
    assert not pend, f"unpaired MoE expert tensors: {list(pend)}"
    if hasattr(g.mm, "close") and only is None:
        g.mm.close()
