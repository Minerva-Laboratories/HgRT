"""MLA latent caches of hgrt.metal: exact, and FoveaKV with optional Glance page selection (results: docs/METAL.md).

A cache row is x = [k_rope after RoPE (64) | latent (r)]. A query q = [q_rope | q_lat] gives token t the score
ir[g, t] q . x_t, with ir = 1 / rms of KV group g times head_dim^-1/2. The values are the latents.

FoveaKV stores a token as x = (m + g lev s) R: the mean m of its 128-token block (rotated, fp16), a 10-bit log gain g per head,
the level lev of a 4-bit code whose 2 high bits are a coarse code, a shrinkage s and a Hadamard rotation R. The row at position t
reads the blocks [0, coded_end(t)) from the codes and the other 128 .. 255 tokens exactly. Two kernels read the codes directly.
With Glance, the rows before position EXACT_UNTIL read every token exactly. The page layout is built at the first coded block.
"""
import math

import mlx.core as mx
import numpy as np

F32, F16, B = mx.float32, mx.float16, 128                       # B: tokens per FoveaKV block and per Glance page
EXACT_UNTIL = 1024                                              # HgRT's GLANCE_EXACT_UNTIL
ROWS = 4                            # an MLX product has at least this number of rows: with equal shapes, a row gets the same
                                    # bits alone and in a speculative block
GLANCE = {"keep": 0.2, "sigma": 1.0, "pages": "clustered"}

_READ = """
  typedef simdgroup_matrix<float, 8, 8> mat;
  #define PAIR(m) reinterpret_cast<thread float2&>(m)
  #define ADD_PRODUCT(C, A, M) { mat r; simdgroup_multiply_accumulate(r, A, M, C); C = r; }
  constexpr int QB = Q / 8;
  const uint W = codes_shape[1] / 4, n = tok_shape[1], lane = thread_index_in_simdgroup, quad = lane / 4;
  const uint row = (quad & 4) + (lane / 2) % 4, col = (quad & 2) * 2 + (lane % 2) * 2;     // this lane: 2 elements of each 8 x 8 matrix
  const uint g = thread_position_in_grid.y, c = thread_position_in_grid.x / 32 * 16;
  const device uint* words = (const device uint*)codes;
  auto level = [&](uint word, uint k) { return lut[FINE ? 4 + ((word >> (4 * k)) & 15) : (word >> (4 * k + 2)) & 3]; };
  auto scale = [&](uint t, uint head) { return exp(-8 + (gain[t * gain_shape[1] + head] + 0.5f) / 64) * (head ? 0.08838834764831845f : 0.125f); };
  mat C[QB][2];
"""
# exp(score - ref) (G, Q, n) of the tokens tok (G, n): one simdgroup reads 16 tokens for the Q queries of a group
_SCORE = mx.fast.metal_kernel(name="hgrt_score", input_names=["codes", "gain", "lut", "tok", "q", "qm", "ir", "ref"], output_names=["y"], source=_READ + """
  uint t[2][2];
  float2 s[QB][2];
  for (int b = 0; b < 2; b++) for (int i = 0; i < 2; i++) t[b][i] = tok[g * n + c + b * 8 + col + i];
  for (int a = 0; a < QB; a++) s[a][0] = s[a][1] = 0;
  for (uint head = 0, w = 0; w < W; head++) {
    for (int a = 0; a < QB; a++) C[a][0] = C[a][1] = mat(0);
    for (const uint end = head ? w + 16 : 8; w < end; w++) {
      mat X[2], A;
      for (int b = 0; b < 2; b++) PAIR(X[b]) = float2(level(words[t[b][0] * W + w], row), level(words[t[b][1] * W + w], row));
      for (int a = 0; a < QB; a++) {
        simdgroup_load(A, q + (g * Q + a * 8) * W * 8 + w * 8, W * 8);
        for (int b = 0; b < 2; b++) ADD_PRODUCT(C[a][b], A, X[b])
      }
    }
    for (int b = 0; b < 2; b++) {
      const float2 k = float2(scale(t[b][0], head), scale(t[b][1], head)) * lut[FINE ? 22 : 20];
      for (int a = 0; a < QB; a++) s[a][b] += PAIR(C[a][b]) * k;
    }
  }
  for (int a = 0; a < QB; a++) for (int b = 0; b < 2; b++) for (int i = 0; i < 2; i++) {
    const uint j = g * Q + a * 8 + row, u = t[b][i];
    const float score = (s[a][b][i] + qm[j * qm_shape[2] + u / 128]) * ir[(j % 16) / (16 / ir_shape[0]) * ir_shape[1] + u];
    y[j * n + c + b * 8 + col + i] = exp(min(score - ref[j], 70.0f));     // 70: the sum of 2^18 tokens stays finite
  }
""")
# sums (16, G, Q, r) of p (G, Q, n) times the values, rotated: one simdgroup adds 1 / 16 of the tokens for 16 channels
_VALUE = mx.fast.metal_kernel(name="hgrt_value", input_names=["codes", "gain", "lut", "tok", "p", "mean"], output_names=["y"], source=_READ + """
  const uint z = thread_position_in_grid.z, w = 8 + c / 8, head = c / 128 + 1;
  for (int a = 0; a < QB; a++) C[a][0] = C[a][1] = mat(0);
  for (uint i = z * (n / 16); i < (z + 1) * (n / 16); i += 8) {
    const uint t = tok[g * n + i + row];
    const float k = scale(t, head) * lut[FINE ? 23 : 21];
    const device half* m = mean + t / 128 * W * 8 + w * 8 + col;
    mat X[2], A;
    for (int b = 0; b < 2; b++) {
      const uint v = words[t * W + w + b];
      PAIR(X[b]) = float2(level(v, col), level(v, col + 1)) * k + float2(m[b * 8], m[b * 8 + 1]);
    }
    for (int a = 0; a < QB; a++) {
      simdgroup_load(A, p + (g * Q + a * 8) * n + i, n);
      for (int b = 0; b < 2; b++) ADD_PRODUCT(C[a][b], A, X[b])
    }
  }
  for (int a = 0; a < QB; a++) for (int b = 0; b < 2; b++) for (int i = 0; i < 2; i++)
    y[((z * tok_shape[0] + g) * Q + a * 8 + row) * (W - 8) * 8 + c + b * 8 + col + i] = PAIR(C[a][b])[i];
""")


def coded_end(t):
    """tokens that the row at position t reads from the codes: the complete blocks older than the window."""
    return max(0, (t + 1 - B) // B) * B


def _pad(x, n=ROWS):
    return x if len(x) >= n else mx.concatenate([x, mx.zeros((n - len(x), *x.shape[1:]), x.dtype)])


def _mul(a, b, dtype=F32):
    """a (M, .., D) @ b (D, n) -> fp32."""
    return (_pad(a).reshape(-1, a.shape[-1]).astype(dtype) @ b.astype(dtype)).reshape(-1, *a.shape[1:-1], b.shape[1])[:len(a)].astype(F32)


class ExactCache:
    """fp16 rows of every token."""
    SAVED = {"x": (0, 1), "ir": (1, 1)}                              # state arrays: (axis, tokens per row), None: whole
    pages, dtype = None, F16                                         # dtype: of the products with exact rows

    def __init__(self, Tmax, d):
        self.D, self.G, self.hg = 64 + d["rank"], d["num_kv_groups"], d["num_heads"] // d["num_kv_groups"]
        T = max((-(-Tmax // B) + 1) * B, EXACT_UNTIL)             # a decode read computes up to 256 rows after coded_end
        self.x, self.ir = mx.zeros((T, self.D), F16), mx.zeros((self.G, T))

    def arrays(self):
        """the arrays to evaluate after a prompt chunk."""
        return [v for o in (self, self.pages) if o for v in vars(o).values() if isinstance(v, mx.array)]

    def attend(self, q, x, ir, p, cs=None):
        """store the rows x at positions p .., read them with the queries q (H, M, D). cs: start of the prompt chunk. None: a
        decode block, read in groups of rows that read the same blocks."""
        n = p + len(x)
        self.store(x, ir, p, n)
        if cs is not None:
            return self.read_chunk(q, p, n)
        q, out = q.transpose(1, 0, 2), []
        while p < n:
            m = min(n - p, 3, B - (p + 1) % B, EXACT_UNTIL - p if p < EXACT_UNTIL else 3)
            out.append(self.read(q[:m], p, self.ready(p)))
            q, p = q[m:], p + m
        return mx.concatenate(out).transpose(1, 0, 2)

    def store(self, x, ir, p, n):
        self.x[p:n], self.ir[:, p:n] = x, ir

    def exact(self, q, K, a, t):
        """scores (M, H, n) of the rows at t .. with the exact rows K of positions a .."""
        s = _mul(q, K.T, self.dtype) * mx.repeat(self.ir[:, a:a + len(K)], self.hg, 0)
        return mx.where(mx.arange(a, a + len(K)) <= mx.arange(t, t + len(q))[:, None, None], s, -mx.inf)

    def ready(self, t):
        """the tokens [0, nc) that the row at position t reads from the codes, which exist after this call."""
        return coded_end(t)

    def read(self, q, t, nc):
        K = self.x[:nc + 2 * B]
        return _mul(mx.softmax(self.exact(q, K, 0, t), -1), K, F16)[..., 64:]

    def read_chunk(self, q, p, n, K=None):
        K, out, mask = self.x[:n] if K is None else K, [], mx.arange(n) <= mx.arange(p, n)[:, None]
        for g in range(self.G):                                      # one key group at a time: 1/4 of the score memory
            s = mx.where(mask, _mul(q[g * self.hg:(g + 1) * self.hg], K.T, F16) * self.ir[g, :n], -mx.inf)
            out.append(_mul(mx.softmax(s, -1), K[:, 64:], F16))
            if n > 8192:
                mx.eval(out[-1])                                     # long context: frees the scores of this group
        return mx.concatenate(out)

    def boundary(self, P):
        """after a prompt of P tokens."""

    def rewind(self, n):
        """forget the rows from position n on."""


class FoveaCache(ExactCache):
    """2 + 2 bits: all coded tokens are scored at 2 bits, and the 10 % with the largest probability in a head are read at 4 bits.
    With glance, both steps read only the pages that the row selects."""
    SAVED = {"ir": (1, 1), "codes": (0, 1), "gain": (0, 1), "mean": (0, B), "tail": (0, None), "base": None, "coded": None}
    dtype = F32

    def __init__(self, Tmax, d, spec, glance=None, prompt="exact"):
        from .foveakv_mla import nested_codebook, rht
        super().__init__(Tmax, d)
        T, (bnd, l4, l2, D4, D2) = len(self.x), nested_codebook()
        to = lambda x: mx.array(x.float().numpy())
        k = (1 - D2, 1 - D4) if spec["shrink"] else (1, 1)
        self.bnd, self.hot, self.prompt = to(bnd), spec["hot_frac"], prompt
        self.lut = mx.concatenate([to(l2), to(l4), mx.array([k[0] ** -0.5, 1 / k[0], k[1] ** -0.5, 1 / k[1]])])
        self.R = to(rht(64, spec["seed"])), to(rht(B, spec["seed"]))
        self.codes, self.gain = mx.zeros((T, self.D // 2), mx.uint8), mx.zeros((T, self.D // B + 1), mx.uint16)
        self.mean, self.x, self.coded = mx.zeros((T // B, self.D), F16), None, 0      # coded: tokens in the codes
        self.tail, self.base = mx.zeros((0, self.D), F16), 0                         # exact rows from position base on
        self.pages = Pages(self, T, glance) if glance else None

    def store(self, x, ir, p, n):
        self.tail, self.ir[:, p:n] = mx.concatenate([self.tail, x]), ir

    def rewind(self, n):
        self.tail = self.tail[:n - self.base]

    def _rotate(self, x):
        return mx.concatenate([_mul(x[..., :64], self.R[0].T), _mul(x[..., 64:].reshape(*x.shape[:-1], -1, B), self.R[1].T).flatten(-2)], -1)

    def ready(self, t):
        nc = 0 if self.pages and t < EXACT_UNTIL else coded_end(t)
        self.encode(nc)
        return nc

    def encode(self, nc):
        """code the blocks before nc. Their exact rows stay: after a rejected draft, an earlier row can read them again."""
        for a in range(self.coded, nc, 8 * B):
            b = min(a + 8 * B, nc)
            x = self.tail[a - self.base:b - self.base].astype(F32).reshape(-1, B, self.D)
            m = mx.mean(x, 1).astype(F16)
            idx, gain = [], []
            for v in mx.split(self._rotate(x - m[:, None].astype(F32)).reshape(b - a, -1, 64), [1], 1):
                v = v.reshape(b - a, -1, 64 if v.shape[1] == 1 else B)
                g = mx.maximum(mx.linalg.norm(v, axis=-1, keepdims=True), 1e-30)
                idx.append(sum((v / g * v.shape[-1] ** 0.5 > e).astype(mx.uint8) for e in self.bnd).reshape(b - a, -1))
                gain.append(mx.clip(mx.floor((mx.log(g[..., 0]) + 8) * 64), 0, 1023).astype(mx.uint16))
            i = mx.concatenate(idx, -1)
            self.codes[a:b], self.gain[a:b] = i[:, 0::2] | (i[:, 1::2] << 4), mx.concatenate(gain, -1)
            self.mean[a // B:b // B] = self._rotate(m).astype(F16)
            mx.eval(self.codes, self.gain, self.mean)
        if nc > self.coded:
            if self.pages:
                self.pages.extend(nc // B)
            self.coded = nc

    def forget(self, nc):
        """drop the exact rows before nc: no later row reads them."""
        if nc > self.base:
            self.tail, self.base = self.tail[nc - self.base:] + 0, nc

    def retire(self, cs):
        """the rule of a prompt chunk that starts at cs: all its rows read the blocks before nc from the codes."""
        nc = 0 if self.pages and cs < EXACT_UNTIL else max(0, (cs - B) // B) * B
        self.encode(nc)
        self.forget(nc)

    def boundary(self, P):
        self.ready(P)
        self.retire(P)                                               # the next row can also start a prompt chunk

    def attend(self, q, x, ir, p, cs=None):
        if cs is None:
            self.forget(self.ready(p))
        elif p == cs and (self.prompt != "exact" or self.base):      # blocks retire at the start of a prompt chunk
            self.retire(cs)
        if self.pages:
            self.pages.observe(q, p)
        return super().attend(q, x, ir, p, cs)

    def read_chunk(self, q, p, n):
        if not self.base:
            return super().read_chunk(q, p, n, self.tail)
        out = []
        for a in range(0, n - p, 32):
            out.append(self.read(q[:, a:a + 32].transpose(1, 0, 2), p + a, self.base, len(self.tail)))
            mx.eval(out[-1])
        return mx.concatenate(out).transpose(1, 0, 2)

    def _codes(self, kernel, tok, x, last, n, *more, fine=False):
        """run a kernel for the rows x (M, H, .): each with its tokens, or a decode block with one token list for all."""
        x = x.reshape(len(tok), -1, x.shape[-1])
        return kernel(inputs=[self.codes, self.gain, self.lut, tok, x, *more], template=[("Q", x.shape[1]), ("FINE", fine)],
                      grid=(n // 16 * 32, len(tok), 16 if kernel is _VALUE else 1), threadgroup=(32, 1, 1),
                      output_shapes=[(*((16,) if kernel is _VALUE else ()), *x.shape[:2], last)], output_dtypes=[F32])[0]

    def read(self, q, t, nc, ne=None):
        """the rows q (M, H, D) at positions t .. -> latents (M, H, r). They read the codes of [0, nc) and ne exact rows."""
        ne = ne or (2 * B if nc or not self.pages else EXACT_UNTIL)
        (M, H, D), E = q.shape, _pad(self.tail[nc - self.base:nc - self.base + ne], ne)
        tail = self.exact(q, E, nc, t)
        if not nc:
            return _mul(mx.softmax(tail, -1), E)[..., 64:]
        tok = self.pages.select(q, nc // B, tail) if self.pages else mx.broadcast_to(mx.arange(nc), (1 if M < 4 else M, nc))
        qr, n = self._rotate(q), tok.shape[1]
        qm = _mul(qr, self.mean[:nc // B].T)

        ref = mx.max(tail, -1, keepdims=True)                        # probabilities relative to the best exact row, normalised last
        tail, total = mx.exp(tail - ref), lambda x: mx.sum(x, -1, keepdims=True)

        def prob(tok, fine):
            n = tok.shape[1]
            return self._codes(_SCORE, tok, qr, n, n, qm.reshape(len(tok), -1, nc // B), self.ir, ref, fine=fine).reshape(M, H, n)
        p = prob(tok, False)
        rank = (mx.sum if self.pages else mx.max)(p / (total(p) + total(tail)), 1)
        k = [math.ceil(self.hot * (n if self.pages else t + i + 1)) for i in range(M)]
        top = min(n, -(-(math.ceil(self.hot * (nc + 2 * B)) if M < 4 else k[-1]) // B) * B)
        i, read = mx.argsort(-rank, -1)[:, :top], mx.arange(top) < mx.array(k)[:, None]      # refined tokens, padded to whole kernels
        hot = mx.take_along_axis(mx.broadcast_to(tok, (M, n)), i, -1)
        p, f = p * mx.put_along_axis(mx.ones((M, n)), i, 1 - read.astype(F32), -1)[:, None], prob(hot, True) * read[:, None]
        v = sum(mx.sum(self._codes(_VALUE, u, x, D - 64, D - 64, self.mean, fine=fine), 0).reshape(M, H, -1, B)
                for u, x, fine in ((tok, p, False), (hot, f, True)))
        return (_mul(tail, E)[..., 64:] + _mul(v, self.R[1]).flatten(-2)) / (total(p) + total(f) + total(tail))


class Pages:
    """Glance: 128-token pages, each with a Gaussian summary per KV group (mean, 8 directions with variances, isotropic
    remainder). A row estimates the probability of every page from the summaries and reads page 0 and the best ones."""
    SAVED = {"mu": (1, B), "U": (1, B), "lam": (1, B), "tmap": (0, 1), "x0": (0, None), "Q": (0, None), "n": None}

    def __init__(self, cache, T, conf):
        self.c, self.conf, NP, G, D = cache, conf, T // B, cache.G, cache.D
        self.mu, self.U, self.lam = mx.zeros((G, NP, D), F16), mx.zeros((G, NP, 8, D), F16), mx.zeros((G, NP, 9))
        self.tmap, self.n, self.x0 = mx.arange(T), 0, mx.zeros((0, D), F16)          # layout, pages summarised, page 0 exactly
        self.Q = mx.zeros((G * cache.hg, EXACT_UNTIL // 4, D), F16)                  # every 4th query, for the layout

    def select(self, q, npg, tail):
        """q (M, H, D) and their exact scores -> the tokens (M, kept 128) that each row reads from the npg complete pages."""
        (M, H, D), c = q.shape, self.c
        m = min(npg, max(1, math.ceil(np.float32(self.conf["keep"]) * np.float32(npg)))) - 1
        if not m:
            return mx.broadcast_to(self.tmap[:B], (M, B))
        g = _pad(q).transpose(1, 0, 2).reshape(c.G, -1, D).astype(F16)
        a, z2 = ((g @ v.swapaxes(1, 2)).astype(F32) for v in (self.mu[:, :npg], self.U[:, :npg].reshape(c.G, -1, D)))
        z2, lam = mx.square(z2).reshape(c.G, -1, npg, 8), self.lam[:, None, :npg]
        quad = mx.sum(z2 * lam[..., :8], -1) + lam[..., 8] * (mx.sum(mx.square(g.astype(F32)), -1, keepdims=True) - mx.sum(z2, -1))
        est = (a + self.conf["sigma"] / 2 * quad).reshape(H, -1, npg).transpose(1, 0, 2)[:M, :, 1:] + math.log(B)
        base = mx.concatenate([c.exact(q, self.x0, 0, B), tail], -1)
        Z = mx.logaddexp(mx.logsumexp(base, -1, keepdims=True), mx.logsumexp(est, -1, keepdims=True))
        best = mx.argsort(-mx.logsumexp(est - Z, 1), -1)[:, :m].astype(mx.int32) + 1
        pages = mx.sort(mx.concatenate([mx.zeros((M, 1), mx.int32), best], 1), -1)
        return self.tmap.reshape(-1, B)[pages].reshape(M, -1)

    def observe(self, q, p):
        """keep the queries at every 4th position before EXACT_UNTIL. A position that is computed again replaces its query."""
        q = q[:, -p % 4:max(0, EXACT_UNTIL - p):4]
        if q.shape[1]:
            i = (p + 3) // 4
            self.Q[:, i:i + q.shape[1]] = q.astype(F16)

    def cluster(self, npg):
        """regroup the tokens of pages 1 .. npg - 1 into pages of similar keys (HgRT's balanced k-means, on the CPU, with the
        second moments of the kept queries as the metric). npg: the pages of the first chunk, or of a whole exact prompt.
        Later pages keep the order of the tokens."""
        self.tmap = mx.arange(len(self.tmap))
        if self.conf["pages"] == "clustered":
            import torch
            from .glance_mla import cluster_map
            to, T, Q = lambda x: torch.from_numpy(np.array(x.astype(F32))), npg * B, self.Q.astype(F32)
            S = Q.swapaxes(1, 2) @ Q / Q.shape[1]
            metric = mx.mean(S.reshape(self.c.G, -1, *S.shape[1:]), 1)
            self.tmap[:T] = mx.array(cluster_map(to(self.c.tail[:T]), to(self.c.ir[:, :T].T), to(metric), npg, T).numpy())

    def extend(self, npg):
        """summarise the pages that became complete, from their exact rows. The first call builds the layout."""
        from .glance_mla import summary_start
        c, orth = self.c, lambda Y: _orth(_orth(Y))
        start = summary_start(c.G, c.D, "cpu").numpy().reshape(c.G, B, c.D, 8)       # shared by the layers with this rank
        if not self.n:
            self.cluster(npg)
            self.x0, self.Q = c.tail[:B] + 0, None
        for a in range(self.n, npg, 32):
            b = min(a + 32, npg)
            tok = self.tmap[a * B:b * B]
            X = (c.tail[tok - c.base].astype(F32) * c.ir[:, tok, None]).reshape(c.G, b - a, B, c.D)
            mu = mx.mean(X, 2, keepdims=True)
            X, U = X - mu, mx.array(start[:, np.arange(a, b) % B].transpose(0, 1, 3, 2))
            for _ in range(6):                                       # subspace iteration for the top 8 directions
                U = orth((X @ U.swapaxes(2, 3)).swapaxes(2, 3) @ X)
            var = mx.sum(mx.square(X @ U.swapaxes(2, 3)), 2) / B
            rest = mx.maximum((mx.sum(X * X, (2, 3)) / B - mx.sum(var, -1)) / (c.D - 8), 0)
            self.mu[:, a:b], self.U[:, a:b] = mu[:, :, 0].astype(F16), U.astype(F16)
            self.lam[:, a:b] = mx.concatenate([var, rest[..., None]], -1)
            mx.eval(self.mu, self.U, self.lam, self.x0)
        self.n = npg


def _orth(Y):
    """orthonormal rows of Y (.., 8, D): Cholesky QR, the 8 x 8 factorisation in fp64 on the CPU."""
    Y = Y * mx.rsqrt(mx.sum(Y * Y, -1, keepdims=True) + 1e-30)
    L = np.linalg.cholesky(np.array(Y @ Y.swapaxes(-1, -2)).astype(np.float64) + 1e-9 * np.eye(8))
    return mx.array(np.linalg.inv(L).astype(np.float32)) @ Y
