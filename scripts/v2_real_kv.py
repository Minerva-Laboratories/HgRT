"""Real keys, values and queries of attention layers for the codec kernel checks (tests/test_dyn_v2.py, HGRT_V2_REAL).

Exact chunked prefill of a PG-19 book through hgrt.generic (Qwen3.5 W8), then per chosen attention layer: K, V of the
first T tokens (T, Hkv, D) bf16 and the queries of the last S positions (S, Hq, D) fp32 (RoPE applied, as decode reads
them), saved as {"k", "v", "q", "P" = T - S}. Teacher-forced decode of positions P..T-1 then reads exactly these.

  python scripts/v2_real_kv.py --model DIR --book FILE --T 131072 --S 256 --layers 3 --out DIR [--regroup 6 8]

--regroup G: also save a single-KV-head copy whose query group is the first G query heads of the layer (real query
statistics for group sizes no local model has; the heads beyond the layer's own group belong to other KV heads)."""
import argparse, os, sys

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(ROOT, "src"), os.path.join(ROOT, "third_party", "sparsepage", "src")]

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--book", required=True)
ap.add_argument("--T", type=int, default=131072)
ap.add_argument("--S", type=int, default=256)
ap.add_argument("--layers", type=int, nargs="+", default=None, help="attention layer ids (default: the middle one)")
ap.add_argument("--regroup", type=int, nargs="*", default=[])
ap.add_argument("--out", required=True)
a = ap.parse_args()

from hgrt import cuda_sched  # noqa: E402
cuda_sched.apply()
os.environ["FOVEAKV_MODEL_DIR"] = os.path.abspath(a.model)
from hgrt.generic import Runner  # noqa: E402

torch.set_num_threads(1)
R = Runner(a.model)
ids = R.tok(open(a.book).read(), add_special_tokens=False)["input_ids"]
assert len(ids) >= a.T, (len(ids), a.T)
ids = torch.tensor(ids[:a.T], device="cuda")
layers = a.layers or [sorted(R.attn_ids)[len(R.attn_ids) // 2]]
os.makedirs(a.out, exist_ok=True)
qcap, P = {}, a.T - a.S
orig = R._prefill_attn


def hook(q, st, T, W):                          # q (1, Hq, t, D) of the chunk; positions st.n - t .. st.n - 1
    i = hook.layer
    if i in layers:
        t = q.shape[2]
        p0 = st.n - t
        lo = max(P, p0)
        if lo < st.n:
            qcap.setdefault(i, []).append(q[0, :, lo - p0:, :].transpose(0, 1).float().cpu())
    return orig(q, st, T, W)


R._prefill_attn = hook
orig_attn = R._attn


def attn(a_, x, cos, sin, cache, prefill, W=None):
    hook.layer = next(i for i, l in enumerate(R.m.model.layers) if getattr(l, "self_attn", None) is a_)
    return orig_attn(a_, x, cos, sin, cache, prefill, W)


R._attn = attn
snap = R.prefill(ids, chunk=1024, extra=64)
tag = os.path.basename(a.book).split(".")[0]
for i in layers:
    st = snap["stores"][i]
    k = st.k[:, :a.T].transpose(0, 1).contiguous().cpu()            # (T, Hkv, D) bf16
    v = st.v[:, :a.T].transpose(0, 1).contiguous().cpu()
    q = torch.cat(qcap[i], 0)                                         # (S, Hq, D)
    assert q.shape[0] == a.S, q.shape
    f = os.path.join(a.out, f"{tag}_T{a.T}_L{i}.pt")
    torch.save(dict(k=k, v=v, q=q, P=P, model=os.path.basename(a.model), layer=i), f)
    print("saved", f, tuple(k.shape), tuple(q.shape), flush=True)
    for g in a.regroup:
        f = os.path.join(a.out, f"{tag}_T{a.T}_L{i}_g{g}.pt")
        torch.save(dict(k=k[:, :1].contiguous(), v=v[:, :1].contiguous(), q=q[:, :g].contiguous(), P=P,
                        model=os.path.basename(a.model), layer=i, regroup=g), f)
        print("saved", f, flush=True)
print(f"peak GPU {torch.cuda.max_memory_allocated() / 2**20:.0f} MiB", flush=True)
