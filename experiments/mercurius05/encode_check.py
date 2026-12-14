"""FoveaKV encoder check on real activations (Mercurius-0.5, every MLA layer): the CUDA encoder (fovea_encode, used by
decode and the compressed prefill; the extension is built with --use_fast_math) and the PyTorch fp32 encoder
(FoveaCodec.encode_codes, used at the boundary of an exact prefill) against an fp64 reference of the same
definition (block mean -> fp16, y = (x - M) R^T, g = |y|, index = bucketize(y / g sqrt(hd)), gain code
floor((log g + 8) 64) clamped; Mercurius-Pipeline quant/kv.py FoveaKV with the fixed 10-bit grid), on the exact
latent / k_rope rows of a real prompt (designed read, exact prefill, so every prompt row is cached exactly).
Per layer and family: tokens whose gain code / any 4-bit index / block mean differs from fp64, and CUDA vs PyTorch.

    python experiments/mercurius05/encode_check.py CKPT --T 8192 --out enc.json
"""
import argparse
import json
import math
import os

import torch
from tokenizers import Tokenizer

from hgrt.foveakv_mla import nested_codebook
from hgrt.mercurius_packed import PackedMercuriusEngine
from hgrt.packed_kernels import ext

FW = "/media/alex/EXT_DISK/mercurius/v2-smoke/data/fw_smoke.txt"
ap = argparse.ArgumentParser()
ap.add_argument("ckpt", nargs="?", default=os.environ.get("HGRT_MERCURIUS05"))
ap.add_argument("--T", type=int, default=8192)
ap.add_argument("--out", required=True)
a = ap.parse_args()
tok = Tokenizer.from_file(os.path.join(a.ckpt, "tokenizer.json"))
ids = tok.encode(open(FW).read(a.T * 8), add_special_tokens=False).ids[:a.T]
e = PackedMercuriusEngine(a.ckpt, Tmax=a.T + 64, fovea_prefill="exact")
e.reset()
e.prefill(ids)
P, blk, win = a.T, e.kvc["block"], e.kvc["window"]
n = P // blk * blk                                           # tokens of complete blocks
s = torch.arange(n, device="cuda")
bnd16 = nested_codebook()[0].to("cuda")


def ref64(x, cod, R):
    """fp64 codes of x (n, C) (exact bf16 values) -> idx (n, C) uint8, gain codes (n, heads), means fp16 (n/blk, C)."""
    hd = cod.hd
    xf = x.double().view(n, -1, hd)
    Mh = xf.view(n // blk, blk, -1, hd).mean(1).half()
    y = (xf - Mh.double().repeat_interleave(blk, 0)) @ R.double().T
    g = y.norm(dim=-1)
    z = y / g.clamp_min(1e-30).unsqueeze(-1) * math.sqrt(hd)
    idx = torch.bucketize(z, bnd16.double()).reshape(n, -1)
    c = torch.floor((torch.log(g.clamp_min(1e-30)) - cod.lo.double()) / cod.span.double() * cod.n).clamp(0, cod.n - 1)
    return idx, c.long(), Mh.reshape(n // blk, -1)


def unpack(codes):
    return torch.stack([codes & 15, codes >> 4], -1).view(codes.shape[0], -1).long()


res = []
for li, d in enumerate(e.layers):
    if d["kind"] != "mla":
        continue
    r = d["r"]
    for fam, x, cod, R, C in (("latent", d["c"], d["cod_c"], e.f_R, r), ("k_rope", d["kr"], d["cod_r"], e.f_R64, 64)):
        nh = C // cod.hd
        gshape = (P, nh) if fam == "latent" else (P,)
        out = {}
        # PyTorch fp32 encoder
        cc, gg = torch.zeros(P, C // 2, dtype=torch.uint8, device="cuda"), torch.zeros(*gshape, dtype=cod.gdtype, device="cuda")
        mm = torch.zeros(P // blk + 1, C, dtype=torch.float16, device="cuda")
        for s0 in range(0, n, 256):                              # as calibrate_fovea: 256 tokens per call
            cod.encode_codes(lambda i, x=x: x[i], s[s0:s0 + 256], cc, gg, mm)
        out["torch"] = (unpack(cc[:n]), gg[:n].long().view(n, -1), mm[:n // blk])
        # CUDA encoder: the exact cache as its ring (RW = its length >= P), row m encodes token pos_m - window
        cc2, gg2, mm2 = torch.zeros_like(cc), torch.zeros_like(gg), torch.zeros_like(mm)
        other = d["kr"] if fam == "latent" else d["c"]               # the kernel encodes both families per launch
        oc = d["cod_r"] if fam == "latent" else d["cod_c"]
        z8 = lambda t: torch.zeros_like(t)
        ocodes = torch.zeros(P, other.shape[1] // 2, dtype=torch.uint8, device="cuda")
        og = torch.zeros(*((P,) if fam == "latent" else (P, other.shape[1] // 128)), dtype=cod.gdtype, device="cuda")
        om = torch.zeros(P // blk + 1, other.shape[1], dtype=torch.float16, device="cuda")
        mine = [x, R, cod.lo, cod.span, cc2, gg2, mm2]
        theirs = [other, e.f_R64 if fam == "latent" else e.f_R, oc.lo, oc.span, ocodes, og, om]
        A, B = (mine, theirs) if fam == "latent" else (theirs, mine)
        ext().fovea_encode(A, B, s + win, n, [win, blk, e.f_gbits])
        out["cuda"] = (unpack(cc2[:n]), gg2[:n].long().view(n, -1), mm2[:n // blk])
        ri, rc, rm = ref64(x[:n], cod, R)
        rec = {"layer": li, "family": fam, "tokens": n}
        for k_, (i_, c_, m_) in out.items():
            rec[k_] = {"gain_code_tokens": int((c_ != rc).any(-1).sum()), "gain_code_maxstep": int((c_ - rc).abs().max()),
                       "index_tokens": int((i_ != ri.view(n, -1)).any(-1).sum()),
                       "index_values": int((i_ != ri.view(n, -1)).sum()),
                       "mean_blocks": int((m_ != rm).any(-1).sum())}
        (i1, c1, m1), (i2, c2, m2) = out["torch"], out["cuda"]
        rec["cuda_vs_torch"] = {"gain_code_tokens": int((c1 != c2).any(-1).sum()), "index_values": int((i1 != i2).sum()),
                                "mean_blocks": int((m1 != m2).any(-1).sum())}
        res.append(rec)
        print(json.dumps(rec), flush=True)
json.dump(res, open(a.out, "w"), indent=1)
