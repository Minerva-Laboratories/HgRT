"""Deterministic k-means centroid sums for glance_mla.balanced_kmeans_lean (the clustered page layout of the prompt).
Ported from Mercurius-Pipeline fix/selector-determinism (selector_triton.CentroidSums, selector.DETERMINISTIC).

index_add_ on CUDA adds a cluster's rows by fp32 atomics in arrival order: the centroids move in their last bits run to
run, some tokens change cluster, and the token map (g_tmap), the page summaries and the selected pages follow. Here
every cluster's rows are added in ascending row order, one row at a time, into an fp64 accumulator, rounded to fp32
once; chunked calls (features streamed from host memory) continue the same chain, so they give the same bits as one
call."""
import torch
import triton
import triton.language as tl


@triton.jit
def _csum_k(X, sx, PERM, START, ACC, D, BD: tl.constexpr):
    """ACC[c, d] += sum of X[PERM[i], d] over i = START[c] .. START[c + 1] - 1, one row at a time in that order, in
    fp64 (each (cluster, column block) is one program: no atomics, a fixed order)."""
    cl = tl.program_id(0)
    d = tl.program_id(1) * BD + tl.arange(0, BD)
    ok = d < D
    a = tl.load(START + cl)
    b = tl.load(START + cl + 1)
    pa = ACC + cl.to(tl.int64) * D + d
    acc = tl.load(pa, mask=ok, other=0.0)
    for i in range(a, b):
        r = tl.load(PERM + i).to(tl.int64)
        acc += tl.load(X + r * sx + d, mask=ok, other=0.0).to(tl.float64)
    tl.store(pa, acc, mask=ok)


class CentroidSums:
    """Per-cluster sums of feature rows (k, D), bit-identical run to run: add(X, lab) per chunk of rows in row order,
    result() -> fp32. Memory: the (k, D) fp64 accumulator plus an int64 sort of the chunk's labels."""

    def __init__(self, k, D, device):
        self.k, self.D = k, D
        self.acc = torch.zeros(k, D, dtype=torch.float64, device=device)

    def add(self, X, lab):
        if lab.numel() == 0:
            return
        X = X if X.stride(-1) == 1 else X.contiguous()
        perm = torch.sort(lab, stable=True).indices
        start = torch.zeros(self.k + 1, dtype=torch.int64, device=lab.device)
        start[1:] = torch.cumsum(torch.bincount(lab, minlength=self.k), 0)
        BD = 256
        _csum_k[(self.k, triton.cdiv(self.D, BD))](X, X.stride(0), perm, start, self.acc, self.D, BD=BD,
                                                   num_warps=2)

    def result(self):
        return self.acc.float()
