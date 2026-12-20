"""Layer-major teacher prefill (docs/teacher_prefill.md): every layer runs over the whole pack of sequences before the
next one is loaded, so one layer's weights and one attention layer's KV store are alive at a time."""
import dataclasses
import math
import time

import torch

from ..rope import yarn_inv_freq
from .kvstore import KVStore, glance_config
from .layers import GDNState, gdn_mixer, moe_block, rms
from .weights import LayerFeeder

YARN_AUTO = ((262144, None), (524288, 2.0), (None, 4.0))       # (longest sequence, factor): none / x2 / x4


@dataclasses.dataclass
class TeacherOptions:
    kv: str = "fovea"                       # "fovea" (2+2+2 codes) | "exact"
    glance: object = True                   # True = the student's read (kvstore.GLANCE), dict = overrides, None = off
    shrink: bool = True
    yarn: object = "auto"                   # "auto" (yarn_schedule by sequence length) | factor > 1 | None
    yarn_schedule: tuple = YARN_AUTO
    attn_chunk: int = 1024
    gdn_chunk: int = 8192
    moe_chunk: int = 16384
    work_bytes: object = None               # bound of an attention row block's logits (default by device)
    stream_device: object = None            # None = the compute device; "cpu" = host (pinned on CUDA runs)
    overlap: bool = True                    # stage the next layer's weights on a thread

    def yarn_factor(self, T):
        if self.yarn is None:
            return None
        if self.yarn != "auto":
            return float(self.yarn)
        for lim, f in self.yarn_schedule:
            if lim is None or T <= lim:
                return f


class Teacher:
    def __init__(self, source, device="cuda", dtype=None, options=None):
        self.src, self.cfg = source, source.cfg
        self.dev = torch.device(device)
        self.cdt = dtype or (torch.bfloat16 if self.dev.type == "cuda" else torch.float32)
        self.o = options or TeacherOptions()
        g = self.o.glance
        self.glance = None if g is None or g is False else glance_config(None if g is True else g)
        self.log = []                       # per layer: dict(layer, kind, s, vram_peak, store_bytes)
        self.stats = {}

    # ------------------------------------------------------------------------------------------ rope
    def _rope(self, T):
        """(inv_freq (rot / 2,), q factor on the rotary channels) for a sequence of T tokens."""
        c, f = self.cfg, self.o.yarn_factor(T)
        if f is None or f <= 1:
            rot = c["rot"]
            return 1.0 / (c["theta"] ** (torch.arange(0, rot, 2, dtype=torch.float32, device=self.dev) / rot)), 1.0
        rs, inv = yarn_inv_freq({"type": "yarn", "factor": f}, c["theta"], c["rot"], c["n_ctx"], self.dev)
        return inv, rs["attention_factor"] ** 2

    def _rot(self, x, cos, sin):
        """HF apply_rotary_pos_emb on the first rot channels; x (n, heads, D), cos / sin (n, rot)."""
        rot = self.cfg["rot"]
        r = x[..., :rot]
        rh = torch.cat([-r[..., rot // 2:], r[..., :rot // 2]], -1)
        return torch.cat([r * cos[:, None] + rh * sin[:, None], x[..., rot:]], -1)

    # ------------------------------------------------------------------------------------------ layers
    def _attn_chunk(self, h, W, store, pos0, inv, qf):
        c = self.cfg
        n, Hq, Hkv, D = h.shape[0], c["Hq"], c["Hkv"], c["hd"]
        qg = (h @ W["q"].T).view(n, Hq, 2 * D)
        q, gate = rms(qg[..., :D], W["qn"], c["eps"]), qg[..., D:].reshape(n, Hq * D)
        k = rms((h @ W["k"].T).view(n, Hkv, D), W["kn"], c["eps"])
        v = (h @ W["v"].T).view(n, Hkv, D)
        ang = torch.arange(pos0, pos0 + n, device=self.dev, dtype=torch.float32)[:, None] * inv
        cos, sin = torch.cat([ang.cos(), ang.cos()], -1).to(h.dtype), torch.cat([ang.sin(), ang.sin()], -1).to(h.dtype)
        q, k = self._rot(q, cos, sin), self._rot(k, cos, sin)
        q = q * D ** -0.5
        if qf != 1.0:                                              # YaRN attention factor squared, rotary part of q
            q = torch.cat([q[..., :c["rot"]] * qf, q[..., c["rot"]:]], -1)
        o = store.attend(q, k, v)
        return (o.reshape(n, Hq * D).to(h.dtype) * torch.sigmoid(gate)) @ W["o"].T

    def _moe(self, x, W):
        c, mc = self.cfg, self.o.moe_chunk
        for a in range(0, x.shape[0], mc):
            xa = x[a:a + mc]
            xa += moe_block(rms(xa, W["ln2"], c["eps"]), W, c["top_k"])
        return x

    # ------------------------------------------------------------------------------------------ prefill
    @torch.no_grad()
    def hidden(self, seqs, stop=None, resume=None):
        """seqs: list of 1-D long tensors (the pack). Returns the stream (sum T, H) after the final norm (compute dtype,
        on the stream device) and the offsets. stop(layer) -> True ends the run before that layer (auto-pause): returns
        (None, offs) and leaves self.paused = (layer, stream); resume = such a pair continues from it."""
        c, o, dev, cdt = self.cfg, self.o, self.dev, self.cdt
        lens = [int(s.numel()) for s in seqs]
        offs = [0]
        for t in lens:
            offs.append(offs[-1] + t)
        sdev = torch.device(o.stream_device) if o.stream_device else dev
        pin = sdev.type == "cpu" and dev.type == "cuda"
        stream = torch.empty(offs[-1], c["H"], dtype=cdt, device=sdev, pin_memory=pin) if pin else \
            torch.empty(offs[-1], c["H"], dtype=cdt, device=sdev)
        for s, a in zip(seqs, offs) if resume is None else ():
            for i in range(0, s.numel(), 65536):
                e = self.src.embed(s[i:i + 65536], sdev, cdt)
                stream[a + i:a + i + e.shape[0]] = e
        ropes = [self._rope(t) for t in lens]
        self.log, cuda = [], dev.type == "cuda"
        agg = dict(rows=0, read_tokens=0, union_tokens=0, coded_tokens=0, refined=0)
        start = 0
        if resume is not None:
            start = resume[0]
            stream.copy_(resume[1])
        self.paused = None
        for li, W in LayerFeeder(self.src, dev, cdt, o.overlap, start):
            if stop is not None and stop(li):
                self.paused = (li, stream)
                return None, offs
            t0 = time.time()
            if cuda:
                torch.cuda.reset_peak_memory_stats()
            full = c["types"][li] == "full_attention"
            S, sb = (o.attn_chunk if full else o.gdn_chunk), 0
            for si, T in enumerate(lens):
                st = KVStore(c, T, dev, cdt, o.kv, self.glance, o.shrink, o.work_bytes) if full else GDNState()
                for a in range(0, T, S):
                    sl = slice(offs[si] + a, offs[si] + min(T, a + S))
                    x = stream[sl].to(dev, non_blocking=True)
                    h = rms(x, W["ln1"], c["eps"])
                    x = x + (self._attn_chunk(h, W, st, a, *ropes[si]) if full else gdn_mixer(h, W, st, c))
                    stream[sl] = self._moe(x, W).to(sdev)
                if full:
                    sb = max(sb, st.nbytes())
                    for k_ in agg:
                        agg[k_] += st.stats[k_]
                del st
            if cuda:
                torch.cuda.synchronize()
            self.log.append(dict(layer=li, kind="attn" if full else "gdn", s=time.time() - t0, store_bytes=sb,
                                 vram_peak=torch.cuda.max_memory_allocated() if cuda else 0))
        self.stats = agg
        fn = self.src.final_norm(dev)
        for a in range(0, offs[-1], 65536):
            stream[a:a + 65536] = rms(stream[a:a + 65536].to(dev), fn, c["eps"]).to(sdev)
        return stream, offs

    @torch.no_grad()
    def write(self, seqs, writer, k=None, stop=None, rows=4096, resume=None):
        """prefill the pack and append its targets to a targets.TargetWriter (hidden kinds: the final-norm states;
        topk: the top-k log-probabilities + tail of the LM head). Returns False if stop() ended the run between layers
        (nothing written for this pack; self.paused holds the state to resume from)."""
        from .targets import topk_logprobs
        if not seqs:
            return True
        stream, offs = self.hidden(seqs, stop, resume)
        if stream is None:
            return False
        head = self.src.lm_head(self.dev, self.cdt) if writer.kind == "topk" else None
        for si, s in enumerate(seqs):
            for a in range(offs[si], offs[si + 1], rows):
                h = stream[a:min(a + rows, offs[si + 1])].to(self.dev)
                if head is None:
                    writer.write_hidden(h)
                else:
                    writer.write_topk(*topk_logprobs(h, head, k or writer.n))
            writer.end_sequence(s)
        return True
