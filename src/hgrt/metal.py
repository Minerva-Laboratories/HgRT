"""Mercurius-0.5 engine for Apple Silicon (MLX + Metal): exact latent cache, chunked prefill, greedy MTP decode.

    e = MetalEngine(path, Tmax=8192)
    ids, stats = e.generate(prompt_ids, 256, eos=248046)

It runs the same mercurius-packed-v1 checkpoint as mercurius_packed.PackedMercuriusEngine, with the weights as stored.
"""
import json
import math
import os
import time
from copy import copy
from functools import partial

import mlx.core as mx
from mlx.utils import tree_map

from .metal_cache import EXACT_UNTIL, GLANCE, ExactCache, FoveaCache

F32, F16 = mx.float32, mx.float16

ROWS = 8                      # up to this number of rows, each row gets the same bits as alone (speculative verification)

# y = x W^T for M <= ROWS rows. The K / 32 groups of a matrix row are split over 16 lanes, and each half simdgroup owns 2
# matrix rows. The M rows share one read of the weights.
_GEMV = mx.fast.metal_kernel(name="hgrt_gemv", input_names=["w", "s", "x"], output_names=["y"], source="""
  const uint G = s_shape[1], N = s_shape[0], lane = thread_index_in_simdgroup & 15;
  const uint r0 = (thread_position_in_grid.x / 32 * 2 + (thread_index_in_simdgroup >> 4)) * 2;
  float acc[M][2];
  for (int m = 0; m < M; m++) acc[m][0] = acc[m][1] = 0;
  for (uint g = lane; g < G; g += 16) {
    float a[M][2];
    for (int m = 0; m < M; m++) a[m][0] = a[m][1] = 0;
    for (int j = 0; j < 4; j++) {
      half4 c0[2], c1[2];                                     // the codes of 8 weights: 4 + 4 (Q8_0), even + odd (Q4_0)
      for (int r = 0; r < 2; r++) {
        const uint i = (r0 + r) * G + g;
        if (Q8) {
          const uint2 b = ((const device uint2*)w)[i * 4 + j];
          c0[r] = half4(as_type<uchar4>(b.x)) - 128; c1[r] = half4(as_type<uchar4>(b.y)) - 128;
        } else {
          const uint b = ((const device uint*)w)[i * 4 + j];
          c0[r] = half4(as_type<uchar4>(b & 0x0f0f0f0fu)) - 8; c1[r] = half4(as_type<uchar4>((b >> 4) & 0x0f0f0f0fu)) - 8;
        }
      }
      for (int m = 0; m < M; m++) {
        const device half4* v = (const device half4*)x + (m * G + g) * 8 + 2 * j;
        const half4 p = v[0], q = v[1], e = Q8 ? p : half4(p.xz, q.xz), o = Q8 ? q : half4(p.yw, q.yw);
        for (int r = 0; r < 2; r++) a[m][r] += dot(float4(c0[r]), float4(e)) + dot(float4(c1[r]), float4(o));
      }
    }
    for (int r = 0; r < 2; r++) for (int m = 0; m < M; m++) acc[m][r] += a[m][r] * float(s[(r0 + r) * G + g]);
  }
  for (int m = 0; m < M; m++) for (int r = 0; r < 2; r++) {
    float a = acc[m][r];
    for (ushort o = 8; o; o >>= 1) a += simd_shuffle_xor(a, o);
    if (lane == 0) y[m * N + r0 + r] = a;
  }
""")

# GDN-2 over T tokens: S = decay S; S += k (write - erase S); o = q S. A simdgroup owns 4 C state columns of one head
# and each lane holds 4 of the 128 keys, so the state stays in registers for the whole chunk.
_GDN2 = mx.fast.metal_kernel(name="hgrt_gdn2", input_names=["q", "k", "decay", "erase", "write", "S"],
                             output_names=["o", "S1"], source="""
  const uint T = q_shape[0], H = q_shape[1], sg = thread_position_in_grid.x / 32, lane = thread_index_in_simdgroup;
  const uint h = sg / (32 / C), c0 = sg % (32 / C) * C;
  float4 s[4][C];
  for (int i = 0; i < 4; i++) for (int c = 0; c < C; c++)
    s[i][c] = ((const device float4*)S)[(h * 128 + lane * 4 + i) * 32 + c0 + c];
  for (uint t = 0; t < T; t++) {
    const uint at = (t * H + h) * 32;
    const float4 qt = ((const device float4*)q)[at + lane], kt = ((const device float4*)k)[at + lane];
    const float4 dt = ((const device float4*)decay)[at + lane], et = ((const device float4*)erase)[at + lane];
    for (int c = 0; c < C; c++) {
      float4 e = 0, r = 0;
      for (int i = 0; i < 4; i++) { s[i][c] *= dt[i]; e += et[i] * s[i][c]; }
      const float4 d = ((const device float4*)write)[at + c0 + c] - simd_sum(e);
      for (int i = 0; i < 4; i++) { s[i][c] += kt[i] * d; r += qt[i] * s[i][c]; }
      r = simd_sum(r);
      if (lane == 0) ((device float4*)o)[at + c0 + c] = r;
    }
  }
  for (int i = 0; i < 4; i++) for (int c = 0; c < C; c++)
    ((device float4*)S1)[(h * 128 + lane * 4 + i) * 32 + c0 + c] = s[i][c];
""")


def _gdn2(S, *rows):
    M = rows[0].shape[0]
    return _GDN2(inputs=[*rows, S], template=[("C", 4)], grid=(32 * 8 * 32, 1, 1), threadgroup=(32, 1, 1),
                 output_shapes=[(M, 32, 128), S.shape], output_dtypes=[F32, F32])


def _mm(a, b):
    """a @ b; few rows: one product per row, so that the result does not depend on the number of rows."""
    return a @ b if a.shape[-2] > 4 * ROWS else (a[..., None, :] @ b[..., None, :, :])[..., 0, :]


_rms = mx.fast.rms_norm                          # (x, weight or None, eps): x rsqrt(mean(x^2) + eps) weight


class Lin:
    """one packed projection, or several with the same format concatenated along the output."""

    def __init__(self, T, quant, *names):
        self.q8 = quant[names[0]]["format"] == "q8_0"
        self.w = mx.concatenate([T[n + (".weight_q8" if self.q8 else ".weight_packed")] for n in names])
        self.w = ((self.w.view(mx.uint8) ^ 128) if self.q8 else self.w).view(mx.uint32)       # Q8_0: q + 128, unsigned
        self.s = mx.concatenate([T[n + ".weight_scale"] for n in names])

    def __call__(self, x):
        (M, _), N, x = x.shape, self.s.shape[0], x.astype(F16)
        if M <= ROWS:
            return _GEMV(inputs=[self.w, self.s, x], template=[("M", M), ("Q8", self.q8)], grid=(N // 4 * 32, 1, 1),
                         threadgroup=(32, 1, 1), output_shapes=[(M, N)], output_dtypes=[F32])[0]
        return mx.quantized_matmul(x, self.w, self.s, (-128 if self.q8 else -8) * self.s, True, 32, 8 if self.q8 else 4).astype(F32)

    def dequant(self, rows=slice(None)):
        s = self.s[rows].astype(F32)
        return mx.dequantize(self.w[rows], s, -8 * s, 32, 4)


class MetalEngine:
    def __init__(self, path, Tmax=8192, chunk=256, draft_vocab=32768, kv="foveakv", glance=None, prompt=None, rope_scaling=None):
        """kv: "foveakv" (2 + 2-bit codes) or "exact" (fp16 rows). Only for foveakv: glance (page selection, on by default):
        False, or a dict over metal_cache.GLANCE; prompt: "compressed" (default: prompt rows read the codes too), or "exact".
        rope_scaling: {"factor": f}, YaRN as in PackedMercuriusEngine."""
        glance = kv == "foveakv" if glance is None else glance
        prompt = prompt or ("compressed" if kv == "foveakv" else "exact")
        if kv not in ("exact", "foveakv") or prompt not in ("exact", "compressed") or kv == "exact" and (glance or prompt != "exact"):
            raise ValueError(f"kv={kv!r}, glance={glance!r}, prompt={prompt!r}")
        if 1024 % chunk:
            raise ValueError("chunk must divide 1024")
        self.kv, self.prompt = kv, prompt
        self.glance = {**GLANCE, **(glance if isinstance(glance, dict) else {})} if glance else None
        cfg = json.load(open(os.path.join(path, "config.json")))
        spec = cfg["mercurius"]
        if spec.get("export_format") != "mercurius-packed-v1":
            raise ValueError(f"{path}: not a mercurius-packed-v1 export")
        manifest = os.path.join(path, "export-manifest.json")        # the checkpoint's identity for saved states
        self.checkpoint = json.load(open(manifest))["files_sha256"]["model.safetensors"] if os.path.exists(manifest) else None
        mx.set_cache_limit(1 << 28)                              # process-wide: freed buffers that MLX keeps for reuse
        T = mx.load(os.path.join(path, "model.safetensors"))
        lin = lambda *names: Lin(T, spec["quant"], *names)
        self.Tmax, self.chunk, self.eps = Tmax, chunk, cfg["rms_norm_eps"]
        self.emb, self.norm = lin("model.embed_tokens"), 1 + T["model.norm.weight"]
        self.layers = []
        for i in range(cfg["num_hidden_layers"]):
            p, s = f"model.layers.{i}.", spec["layers"][str(i)]
            d = {"ln1": mx.full(self.norm.shape, T[p + "input_layernorm.weight"]),
                 "ln2": mx.full(self.norm.shape, T[p + "post_attention_layernorm.weight"]),
                 "gu": lin(p + "mlp.gate_proj", p + "mlp.up_proj"), "down": lin(p + "mlp.down_proj")}
            if "linear_attn" in s:
                p += "linear_attn."
                d.update(qkv=lin(p + "in_proj_qkv"), z=lin(p + "in_proj_z"), o=lin(p + "out_proj"),
                         gates=lin(p + "in_proj_a", p + "in_proj_be", p + "in_proj_bw"), conv=T[p + "conv1d"].astype(F32),
                         A=mx.exp(T[p + "A_log"]), dt=T[p + "dt_bias"], gn=T[p + "norm.weight"], gn_eps=s["linear_attn"]["eps"])
            else:
                a = s["self_attn"]
                p += "self_attn."
                H, G, D, rd, r = a["num_heads"], a["num_kv_groups"], a["head_dim"], a["rotary_dim"], a["rank"]
                # the query maps folded into one matrix per head: q -> [q_rope before RoPE (rd) | q_lat (r)]
                U, up = mx.tile(T[p + "rorope"].astype(F32), (1, 1, 2)), lin(p + "up_k").dequant()
                lat = mx.concatenate([mx.sum(U[:, 1:, :, None] * up[:(G - 1) * rd].reshape(1, G - 1, rd, r), 1),
                                      mx.repeat(up[(G - 1) * rd:].reshape(G, D - rd, r), H // G, 0)], 1)
                rope = mx.concatenate([mx.eye(rd) * U[:, :1], mx.zeros((H, D - rd, rd))], 1)
                d.update(a, qdk=lin(p + "q_proj", p + "down", p + "k_rms", p + "k_rope"), o=lin(p + "o_proj"),
                         qn=1 + T[p + "q_norm.weight"], Q=T[p + "q_map"] @ mx.concatenate([rope, lat], -1),
                         V=lin(p + "up_v").dequant().reshape(G, D, r).transpose(0, 2, 1))
            d["f"] = mx.compile(partial(self._gdn2 if "conv" in d else self._mla_in, d))
            d["f_out"] = mx.compile(partial(self._mla_out, d))
            self.layers.append(d)
            mx.eval([v for v in d.values() if isinstance(v, mx.array)] + [v for l in d.values() if isinstance(l, Lin) for v in (l.w, l.s)])
        self.freq = 1.0 / cfg["rope_parameters"]["rope_theta"] ** (mx.arange(0, rd, 2).astype(F32) / rd)
        self.qscale = 1.0                                            # YaRN: the attention factor squared, on q_rope
        if rope_scaling:
            s, n0, base = float(rope_scaling["factor"]), cfg["max_position_embeddings"], cfg["rope_parameters"]["rope_theta"]
            corr = lambda turns: rd * math.log(n0 / (turns * 2 * math.pi)) / (2 * math.log(base))
            lo, hi = max(math.floor(corr(32)), 0), min(math.ceil(corr(1)), rd - 1)
            ramp = mx.clip((mx.arange(rd // 2) - lo) / max(hi - lo, 1e-3), 0, 1)
            self.freq, self.qscale = self.freq * (1 - ramp + ramp / s), (0.1 * math.log(s) + 1) ** 2
        self.mtp = None
        if "mtp.fc" in spec["quant"]:
            p, norm = "mtp.layer.", lambda n: 1 + T["mtp." + n + ".weight"].astype(F32)
            s, self.mtp_shape = p + "self_attn.", (cfg["num_attention_heads"], cfg["num_key_value_heads"], cfg["head_dim"])
            m = self.mtp = {"fc": lin("mtp.fc"), "e": norm("pre_fc_norm_embedding"), "h": norm("pre_fc_norm_hidden"),
                            "ln1": norm("layer.input_layernorm"), "ln2": norm("layer.post_attention_layernorm"), "norm": norm("norm"),
                            "qkv": lin(s + "q_proj", s + "k_proj", s + "v_proj"), "o": lin(s + "o_proj"),
                            "qn": norm("layer.self_attn.q_norm"), "kn": norm("layer.self_attn.k_norm"),
                            "gu": lin(p + "mlp.gate_proj", p + "mlp.up_proj"), "down": lin(p + "mlp.down_proj")}
            m["head"] = copy(self.emb)                               # the tied head's first rows: the frequent tokens
            m["head"].w, m["head"].s = self.emb.w[:draft_vocab], self.emb.s[:draft_vocab]
            m["f"], m["f_out"] = mx.compile(self._mtp_in), mx.compile(self._mtp_out)
        self.fovea = spec.get("kv_cache")
        self.reset()

    def reset(self):
        self.pos, self.state, self.tokens, self.h = 0, [], [], mx.zeros((0, len(self.norm)))
        if self.mtp:
            self.mtp_kv = [mx.zeros((1, self.mtp_shape[1], self.Tmax, self.mtp_shape[2]), F16) for _ in range(2)]
        for d in self.layers:
            if "conv" in d:
                self.state.append([mx.zeros((3, d["conv"].shape[0])), mx.zeros((32, 128, 128))])
            elif self.kv == "exact":
                self.state.append(ExactCache(self.Tmax, d))
            else:
                self.state.append(FoveaCache(self.Tmax, d, self.fovea, self.glance, self.prompt))

    # The layer parts without a growing shape are pure functions, so that mx.compile fuses their small operations.
    def _mlp(self, d, h):
        g, u = mx.split(d["gu"](_rms(h, d["ln2"], self.eps)), 2, -1)
        return h + d["down"](g * mx.sigmoid(g) * u)

    def _gdn2(self, d, h, conv, S):
        x, M = _rms(h, d["ln1"], self.eps), h.shape[0]
        u = mx.concatenate([conv, d["qkv"](x)])
        y = sum(u[k:k + M] * d["conv"][:, k] for k in range(4))
        q, k, v = mx.split((y * mx.sigmoid(y)).reshape(M, 3, 32, 128), 3, 1)
        q, k = (_rms(t[:, 0], None, 1e-6 / 128) / 128 ** 0.5 for t in (q, k))                      # unit L2 norm
        a, be, bw = mx.split(d["gates"](x).reshape(M, 3, 32, 128), 3, 1)
        decay = mx.exp(-d["A"] * mx.logaddexp(a[:, 0] + d["dt"], 0))
        rows = [q / 128 ** 0.5, k, decay, mx.sigmoid(be[:, 0]) * k, mx.sigmoid(bw[:, 0]) * v[:, 0]]
        o, S = _gdn2(S, *rows)
        z = d["z"](x)
        h = h + d["o"](_rms(o, d["gn"], d["gn_eps"]).reshape(M, -1) * z * mx.sigmoid(z))
        # _rewind needs u and rows. A long chunk returns only the new conv state, in a buffer of its own (take, not a slice)
        return (self._mlp(d, h), u, S, rows) if M <= ROWS else (self._mlp(d, h), mx.take(u, mx.arange(M, M + 3), 0), S, [])

    def _rope(self, x, pos):
        ang = pos[:, None] * self.freq
        c, s = mx.cos(ang), mx.sin(ang)
        a, b = mx.split(x, 2, -1)
        return mx.concatenate([a * c - b * s, b * c + a * s], -1)

    def _mla_in(self, d, h, pos):
        """h -> queries (H, M, rd + r), cache rows [k_rope | c], 1 / rms per key group, output gate."""
        M, H, G, D, rd, r = h.shape[0], *(d[k] for k in ("num_heads", "num_kv_groups", "head_dim", "rotary_dim", "rank"))
        y = d["qdk"](_rms(h, d["ln1"], self.eps))
        qg, c, krms, kr = mx.split(y, [2 * H * D, 2 * H * D + r, 2 * H * D + r + G * D], -1)
        q, gate = mx.split(qg.reshape(M, H, 2 * D).transpose(1, 0, 2), 2, -1)
        q = _mm(_rms(q, d["qn"], d["qk_eps"]), d["Q"])
        q = mx.concatenate([self._rope(q[..., :rd], pos) * self.qscale, q[..., rd:]], -1).astype(F16)
        ir = mx.rsqrt(mx.mean(mx.square(krms.reshape(M, G, D)), -1) + d["qk_eps"]).T
        return q, mx.concatenate([self._rope(kr, pos), c], -1).astype(F16), ir / D ** 0.5, mx.sigmoid(gate)

    def _mla_out(self, d, h, o, gate):
        G, r, D = d["V"].shape
        o = _mm(o.astype(F32).reshape(G, -1, r), d["V"]).reshape(gate.shape) * gate
        return self._mlp(d, h + d["o"](o.transpose(1, 0, 2).reshape(h.shape[0], -1)))

    def _forward(self, toks, cs=None):
        """toks (M,) at positions pos .. pos + M - 1 -> the final hidden rows. cs: start of the prompt chunk they belong to;
        None: a decode block of at most ROWS rows."""
        p, n = self.pos, self.pos + toks.shape[0]
        if n > self.Tmax:
            raise ValueError(f"{n} tokens > Tmax {self.Tmax}")
        h, pos, self.undo = self.emb.dequant(toks), mx.arange(p, n).astype(F32), []
        for d, st in zip(self.layers, self.state):
            if "conv" in d:
                S = st[1]
                h, u, st[1], rows = d["f"](h, st[0], S)
                st[0] = u[-3:]
                if cs is None and n - p > 1:
                    self.undo.append((st, u, S, rows))
                continue
            q, x, ir, gate = d["f"](h, pos)
            h = d["f_out"](h, st.attend(q, x, ir, p, cs), gate)
            if cs is None:
                mx.async_eval(h)                                     # the GPU starts while Python builds the next layers
        self.pos = n
        return _rms(h, self.norm, self.eps)

    def _caches(self):
        return [st for st in self.state if not isinstance(st, list)]

    def _arrays(self):
        """every array of the state."""
        return [a for st in self.state for a in (st if isinstance(st, list) else st.arrays())]

    def _rewind(self, n):
        """keep only the first n rows of the last _forward (at most ROWS rows)."""
        drop = (len(self.undo[0][1]) - 3 if self.undo else n) - n
        if drop:
            self.pos -= drop
            for c in self._caches():
                c.rewind(self.pos)
            for st, u, S, rows in self.undo:
                st[0], st[1] = u[n:n + 3], _gdn2(S, *(r[:n] for r in rows))[1]
        self.undo = []

    # ---- MTP head: (hidden row i, token i + 1) at positions pos0 + i -> the hidden row that predicts token i + 2
    def _mtp_in(self, h, toks, pos):
        m, (H, G, D), M = self.mtp, self.mtp_shape, len(h)
        z = m["fc"](mx.concatenate([_rms(self.emb.dequant(toks), m["e"], self.eps), _rms(h, m["h"], self.eps)], -1))
        qg, k, v = mx.split(m["qkv"](_rms(z, m["ln1"], self.eps)), [2 * H * D, 2 * H * D + G * D], -1)
        q, gate = mx.split(qg.reshape(M, H, 2 * D).transpose(1, 0, 2), 2, -1)
        rd = 2 * len(self.freq)
        q, k = (mx.concatenate([self._rope(t[..., :rd], pos), t[..., rd:]], -1).astype(F16)[None] for t in
                (_rms(q, m["qn"], self.eps), _rms(k.reshape(M, G, D).transpose(1, 0, 2), m["kn"], self.eps)))
        return z, q, k, v.reshape(M, G, D).transpose(1, 0, 2).astype(F16)[None], mx.sigmoid(gate)

    def _mtp_out(self, z, o, gate):
        z = z + self.mtp["o"]((o[0].astype(F32) * gate).transpose(1, 0, 2).reshape(len(z), -1))
        return _rms(self._mlp(self.mtp, z), self.mtp["norm"], self.eps)

    def _mtp(self, h, toks, pos0, fill=False):
        n = pos0 + len(h)
        mx.eval(toks)                                                # MLX copies a cache that an unfinished draft still reads
        z, q, k, v, gate = self.mtp["f"](h, toks, mx.arange(pos0, n).astype(F32))
        for c, new in zip(self.mtp_kv, (k, v)):
            c[:, :, pos0:n] = new
        if not fill:
            K, V = (c[:, :, :n] for c in self.mtp_kv)
            o = mx.fast.scaled_dot_product_attention(q, K, V, scale=self.mtp_shape[2] ** -0.5, mask="causal" if len(h) > 1 else None)
            return self.mtp["f_out"](z, o, gate)

    def step(self, toks):
        """logits of the last row of toks (M,)."""
        self.h = self._forward(toks)[-1:]
        return self.emb(self.h)

    def prefill(self, prompt, mtp=False):
        """logits after the prompt; the first pos tokens are in the state already. mtp: also fill the MTP cache."""
        start = self.pos
        if len(prompt) <= start:
            raise ValueError("empty prompt")
        ids, pend = mx.array(prompt), start - len(self.h)
        if mtp and start:                                            # the rows whose next token was not known yet
            self._mtp(self.h, ids[pend + 1:start + 1], pend, fill=True)
        while self.pos < len(prompt):                                # prompt chunks end at EXACT_UNTIL and 1,024 tokens later ..
            a = self.pos
            cs = start if a < EXACT_UNTIL else max(start, EXACT_UNTIL) + (a - max(start, EXACT_UNTIL)) // 1024 * 1024
            end = min(a + self.chunk, EXACT_UNTIL if a < EXACT_UNTIL else cs + 1024)
            h = self._forward(ids[a:end], cs)
            nxt = ids[a + 1:end + 1]                                 # MTP cache entry i needs token i + 1
            if mtp and len(nxt):
                self._mtp(h[:len(nxt)], nxt, a, fill=True)
            mx.eval(h, self._arrays(), self.mtp_kv if mtp else [])
        for c in self._caches():
            c.boundary(self.pos)
        self.h = h[-1:]
        return self.emb(self.h)

    def generate(self, prompt, n, eos=None, k=2, stream=lambda new: None):
        """greedy: the prompt, then up to n tokens. k: MTP drafts per block, 0 .. ROWS - 1. Every k gives the same tokens.
        A prompt that continues the tokens in the state (a conversation) processes only its new part. stream(new ids) is
        called while the tokens appear. Returns (ids, stats)."""
        if not 0 <= k < ROWS:
            raise ValueError(f"k = {k}: use 0 .. {ROWS - 1} drafts")
        if len(prompt) + n > self.Tmax:
            raise ValueError(f"prompt of {len(prompt)} + {n} tokens > Tmax {self.Tmax}")
        k = k if self.mtp else 0
        if not self.pos or len(prompt) <= self.pos or list(prompt[:self.pos]) != self.tokens[:self.pos]:
            self.reset()
        t0, new = time.perf_counter(), len(prompt) - self.pos
        x = mx.argmax(self.prefill(prompt, mtp=k != 0), -1)
        mx.eval(x)
        t1 = time.perf_counter()
        out, stats = self._plain(x, n, eos, stream) if k == 0 else self._speculative(x.item(), n, eos, k, stream)
        self.tokens = list(prompt) + out                             # the last one is not processed yet: it is in no cache
        return out, {"prefilled": new, "prefill_s": t1 - t0, "ms_per_token": (time.perf_counter() - t1) * 1e3 / max(len(out) - 1, 1), **stats}

    def _plain(self, x, n, eos, stream):
        out = []
        while len(out) < n:
            y = mx.argmax(self.step(x), -1) if len(out) + 1 < n else x      # queue the next step before reading this token
            mx.async_eval(y)
            out.append(x.item())
            stream(out[-1:])
            if out[-1] == eos:
                break
            x = y
        return out, {}

    def _speculative(self, x, n, eos, k, stream):
        out, h, new, blocks, drafted = [x], self.h, [x], 0, 0
        stream(new)
        while len(out) < n and out[-1] != eos:
            t, base = mx.array(new), self.pos - len(new)
            block = [t[-1:]]
            for _ in range(min(k, n - len(out) - 1)):                # one lazy graph: the drafts, then their verification
                h = self._mtp(h, t, base)[-1:]
                base += len(t)
                t = mx.argmax(self.mtp["head"](h), -1)
                block.append(t)
            block = mx.concatenate(block)
            mx.async_eval(block)
            h = self._forward(block)
            y = mx.argmax(self.emb(h), -1)
            mx.eval(y)
            d, y = block.tolist()[1:], y.tolist()
            acc = next((i for i, a in enumerate(d) if a != y[i]), len(d))
            if eos in y[:acc + 1]:
                acc = y.index(eos)
            self._rewind(acc + 1)
            h, new = h[:acc + 1], y[:acc + 1]
            out += new
            stream(new)
            blocks, drafted = blocks + 1, drafted + len(d)
        self.h = h
        return out, {"blocks": blocks, "drafted": drafted}

    # ---- an earlier state in memory. The arrays that are indexed by position stay: their rows before pos do not change.
    def snapshot(self):
        whole = lambda o: {k: getattr(o, k) for k, v in o.SAVED.items() if v is None or v[1] is None}
        s = self.h, [list(st) if isinstance(st, list) else [whole(o) for o in (st, st.pages) if o] for st in self.state]
        s = self.pos, *tree_map(lambda v: mx.array(v) if isinstance(v, mx.array) else v, s)
        mx.eval(s[1:])
        return s

    def restore(self, s):
        self.pos, self.h, state = s[0], *tree_map(lambda v: mx.array(v) if isinstance(v, mx.array) else v, s[1:])
        for i, (st, v) in enumerate(zip(self.state, state)):
            if isinstance(st, list):
                self.state[i] = v
            else:
                for o, d in zip((st, st.pages), v):
                    vars(o).update(d)

    # ---- the state on disk: resume a conversation without a new prefill
    def _parts(self):
        """name -> array up to the position, or the owner and the name of a number."""
        arrays, numbers = {"h": self.h}, {}
        for i, st in enumerate(self.state):
            if isinstance(st, list):
                arrays[f"{i}.conv"], arrays[f"{i}.S"] = st
                continue
            for o, tag in ((st, "cache"), (st.pages, "pages")):
                for k, v in vars(o).items() if o else ():
                    if k in o.SAVED:
                        name = f"{i}.{tag}.{k}"
                        if isinstance(v, mx.array):
                            ax, unit = o.SAVED[k]
                            arrays[name] = v if unit is None else v[(slice(None),) * ax + (slice(-(-self.pos // unit)),)]
                        else:
                            numbers[name] = v
        for i, v in enumerate(self.mtp_kv if self.mtp else ()):
            arrays[f"mtp.{i}"] = v[:, :, :self.pos]
        return arrays, numbers

    def _identity(self):
        return {"format": "hgrt-metal-state-2", "checkpoint": self.checkpoint, "kv": self.kv, "prompt": self.prompt,
                "glance": json.loads(json.dumps(self.glance)), "mtp": bool(self.mtp), "qscale": self.qscale}

    def save_state(self, path):
        """write the state (no weights) to the directory path."""
        os.makedirs(path, exist_ok=True)
        arrays, numbers = self._parts()
        mx.save_safetensors(os.path.join(path, "state.safetensors"), {k: mx.contiguous(v) for k, v in arrays.items() if v.size})
        with open(os.path.join(path, "manifest.json"), "w") as f:
            json.dump({**self._identity(), "tokens": self.tokens, "pos": self.pos, "numbers": numbers}, f)

    def load_state(self, path):
        """load a state of the same checkpoint and options; Tmax may differ. generate() then continues its tokens."""
        with open(os.path.join(path, "manifest.json")) as f:
            m = json.load(f)
        diff = [k for k, v in self._identity().items() if m.get(k) != v]
        if diff or m["pos"] > self.Tmax:
            raise ValueError(f"{path}: the state does not fit this engine ({', '.join(diff) or 'Tmax'})")
        self.reset()
        self.tokens, self.pos = m["tokens"], m["pos"]
        for name, v in {**m["numbers"], **mx.load(os.path.join(path, "state.safetensors"))}.items():
            if name == "h":
                self.h = v
            elif name.startswith("mtp."):
                self.mtp_kv[int(name[4:])][:, :, :self.pos] = v
            elif name.count(".") == 1:
                self.state[int(name.split(".")[0])][name.endswith("S")] = v
            else:
                i, tag, k = name.split(".")
                o = self.state[int(i)] if tag == "cache" else self.state[int(i)].pages
                if isinstance(v, mx.array) and o.SAVED[k][1]:
                    getattr(o, k)[(slice(None),) * o.SAVED[k][0] + (slice(v.shape[o.SAVED[k][0]]),)] = v
                else:
                    setattr(o, k, v)
        mx.eval(self._arrays(), self.h, self.mtp_kv if self.mtp else [])
