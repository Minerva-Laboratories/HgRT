"""Qwen3.6-35B-A3B MTP head (the FP8 release's mtp.safetensors) -> files hgrt.moe.mtp loads.

    mtp_convert.py mtp.safetensors OUTDIR [--types Q4_K,Q4_K,Q5_K]

OUTDIR/mtp_experts.gguf: the 256 routed experts as one GGUF layer (blk.0.ffn_{gate,up,down}_exps), quantised by
ggml's own quantiser to the main file's expert types (default Q4_K / Q4_K / Q5_K), so the expert tiers and kernels
take it as they are.  OUTDIR/mtp_dense.pt: everything else, dequantised from FP8 (128 x 128 blocks) to bf16.
The head only drafts: its precision changes the acceptance rate, never the verified tokens."""
import argparse
import ctypes as C
import json
import os
import struct

import numpy as np
import torch

from hgrt.moe import cpu
from hgrt.moe.gguf_index import TYPES

ap = argparse.ArgumentParser()
ap.add_argument("src")
ap.add_argument("out")
ap.add_argument("--types", default="Q4_K,Q4_K,Q5_K")
a = ap.parse_args()
TID = {v[0]: k for k, v in TYPES.items()}
types = [TID[t] for t in a.types.split(",")]

with open(a.src, "rb") as f:
    n = struct.unpack("<Q", f.read(8))[0]
    hdr = json.loads(f.read(n))
base = 8 + n
hdr.pop("__metadata__", None)
DT = {"BF16": torch.bfloat16, "F8_E4M3": torch.float8_e4m3fn, "F32": torch.float32}
mm = np.memmap(a.src, np.uint8, "r")


def raw(name):
    h = hdr[name]
    s, e = h["data_offsets"]
    t = torch.from_numpy(np.array(mm[base + s: base + e])).view(DT[h["dtype"]])
    return t.reshape(h["shape"])


def weight(name):
    """fp32; FP8 weights times their 128 x 128 block scales"""
    w = raw(name)
    if w.dtype != torch.float8_e4m3fn:
        return w.float()
    s = raw(name + "_scale_inv").float()
    s = s.repeat_interleave(128, 0)[:w.shape[0]].repeat_interleave(128, 1)[:, :w.shape[1]]
    return w.float() * s


L = cpu.lib()  # loads ggml (moe_init) so its quantiser is resident
gb = C.CDLL(os.path.join(os.environ.get("HGRT_GGML_DIR", cpu._DEF_GGML), "libggml-base.so"))
gb.ggml_quantize_chunk.restype = C.c_size_t
gb.ggml_quantize_chunk.argtypes = [C.c_int, C.c_void_p, C.c_void_p, C.c_int64, C.c_int64, C.c_int64, C.c_void_p]


def quant(w, t):
    """(rows, row_len) fp32 -> ggml type t bytes"""
    w = np.ascontiguousarray(w, np.float32)
    rows, k = w.shape
    _, bpb, vpb = TYPES[t]
    out = np.empty(rows * k // vpb * bpb, np.uint8)
    got = gb.ggml_quantize_chunk(t, w.ctypes.data, out.ctypes.data, 0, rows, k, None)
    assert got == out.nbytes, (got, out.nbytes)
    return out


os.makedirs(a.out, exist_ok=True)
E = 256
P = "mtp.layers.0.mlp.experts.{}.{}_proj.weight"
blobs, shapes = [], []
err = []
for j, part in enumerate(("gate", "up", "down")):
    chunks = []
    for e in range(E):
        w = weight(P.format(e, part)).numpy()                  # gate/up (512, 2048), down (2048, 512)
        q = quant(w, types[j])
        chunks.append(q)
        if e < 4:
            back = cpu.dequant(types[j], q, w.size).reshape(w.shape)
            err.append(float(np.abs(back - w).mean() / np.abs(w).mean()))
    blobs.append(np.concatenate(chunks))
    rows, k = w.shape
    shapes.append((k, rows, E))                                # ggml order: row length, rows, experts
print("expert quantisation relative mean |error| (first 4 experts per matrix):", np.round(err, 4))

# GGUF v3: metadata, tensor table, data aligned to 32
ALIGN = 32
kv = [("general.architecture", "mtp"), ("mtp.block_count", 1), ("mtp.expert_count", E), ("mtp.expert_used_count", 8)]


def s_(x):
    b = x.encode()
    return struct.pack("<Q", len(b)) + b


head = struct.pack("<4sIQQ", b"GGUF", 3, 3, len(kv))
for k, v in kv:
    head += s_(k) + (struct.pack("<I", 8) + s_(v) if isinstance(v, str) else struct.pack("<II", 4, v))
off = 0
offs = []
for name, sh, t, b in zip(("gate", "up", "down"), shapes, types, blobs):
    head += s_(f"blk.0.ffn_{name}_exps.weight") + struct.pack("<I", 3) + struct.pack("<3Q", *sh) + struct.pack("<IQ", t, off)
    offs.append(off)
    off = (off + b.nbytes + ALIGN - 1) // ALIGN * ALIGN
with open(os.path.join(a.out, "mtp_experts.gguf"), "wb") as f:
    f.write(head)
    f.write(b"\0" * ((-len(head)) % ALIGN))
    d0 = f.tell()
    for o, b in zip(offs, blobs):
        f.seek(d0 + o)
        f.write(b.tobytes())

dense = {}
for name in hdr:
    if ".experts." in name or name.endswith("_scale_inv"):
        continue
    dense[name[len("mtp."):]] = weight(name).to(torch.bfloat16)
torch.save(dense, os.path.join(a.out, "mtp_dense.pt"))
print("dense tensors:", len(dense), "MiB", sum(t.numel() * 2 for t in dense.values()) >> 20)
print("experts MiB", sum(b.nbytes for b in blobs) >> 20)
