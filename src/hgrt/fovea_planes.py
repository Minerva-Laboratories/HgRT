"""FoveaKV 2+2 codes as two 2-bit planes (the Mercurius engine's refinement-plane offload, fovea_offload=True).

The 4-bit code n of a channel is coarse (n >> 2) and refinement (n & 3). Both planes are pair-packed: 32-bit word k of a
plane covers nibble words 2k and 2k + 1 of the 4-bit layout (8 channels each): channel i of word 2k at bits 4i..4i+1, of
word 2k + 1 at bits 4i+2..4i+3. A kernel rebuilds a nibble word with two masks and a shift (packed_ops.cu fv_join_*).
The coarse plane stays on the GPU, the refinement plane lives in pinned host memory."""
import torch

M3, MC = 0x33333333, 0xCCCCCCCC


def _w(u8):
    return u8.contiguous().view(torch.int32).to(torch.int64) & 0xFFFFFFFF


def _u8(w):
    return torch.where(w >= 2 ** 31, w - 2 ** 32, w).to(torch.int32).view(torch.uint8)


def split(nib):
    """(n, B) 4-bit codes (2 channels per byte) -> coarse, refinement planes (n, B / 2) each"""
    w = _w(nib)
    e, o = w[:, 0::2], w[:, 1::2]
    return _u8(((e >> 2) & M3) | (o & MC)), _u8((e & M3) | ((o << 2) & MC))


def join(c, r=None):
    """planes -> (n, 2 B) 4-bit codes; r None: refinement 0 (the coarse level n >> 2 is exact)"""
    C = _w(c)
    R = _w(r) if r is not None else torch.zeros_like(C)
    e, o = ((C & M3) << 2) | (R & M3), (C & MC) | ((R & MC) >> 2)
    return _u8(torch.stack([e, o], -1).view(C.shape[0], -1))


class Planes:
    """an encode_codes target: rows of 4-bit codes written as the two planes (refinement plane on pinned host)"""

    def __init__(self, coarse, refine):
        self.c, self.r = coarse, refine

    def index_copy_(self, dim, idx, rows):
        c, r = split(rows)
        self.c.index_copy_(0, idx.to(self.c.device), c.to(self.c.device))
        self.r.index_copy_(0, idx.to(self.r.device), r.to(self.r.device))
        return self
