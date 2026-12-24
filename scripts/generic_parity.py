"""Emitted-token check of hgrt.generic against the FoveaKV paper runner (one implementation per process).

  python scripts/generic_parity.py run --impl hgrt  --out h.json --models DIR... --reads bf16 dyn10 [--graph]
  python scripts/generic_parity.py run --impl paper --paper <FoveaKV-paper copy> --out p.json ...
  python scripts/generic_parity.py compare p.json h.json

The paper runner lives in the private FoveaKV paper repository; give a writable copy (its kernels build inside it).
--impl hgrt reads with HgRT's FoveaKV checkout, or with HGRT_FOVEAKV=<dir> (e.g. the same copy, to compare one codec)."""
import argparse, glob, json, os, sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def prompt_text():
    import transformers
    base = os.path.dirname(transformers.__file__)
    return "".join(open(f).read() for f in sorted(glob.glob(os.path.join(base, "models", "llama", "*.py"))))


def run(a):
    sys.path[:0] = [os.path.join(ROOT, "src"), os.path.join(ROOT, "third_party", "sparsepage", "src")]
    os.environ["FOVEAKV_DEVICE"] = a.device
    if a.device == "cpu":                           # exact 16-bit read only: the compressed reads need CUDA kernels
        assert a.reads == ["bf16"] and not a.graph, "--device cpu: --reads bf16, no --graph"
    else:
        from hgrt import cuda_sched
        cuda_sched.apply()
    md = os.path.abspath(a.model)
    os.environ["FOVEAKV_MODEL_DIR"] = md
    if a.impl == "paper":
        sys.path.insert(0, os.path.abspath(a.paper))
        from gpu.runner import DEV, Runner, configure
        configure(md)
        from gpu import eval_bench as EB
        stop_ids = EB.stop_ids
    else:
        from hgrt.generic import Runner, generate, stop_ids
        from hgrt.generic.config import DEV
    import torch
    torch.set_num_threads(a.threads)
    R = Runner(md)
    ids = R.tok(prompt_text(), add_special_tokens=False)["input_ids"]
    stops = stop_ids(R)
    out = json.load(open(a.out)) if os.path.exists(a.out) else {}
    decode = R.tok.decode
    for T in a.T:
        keys = [f"{os.path.basename(md)} {read} T={T} suffix={a.suffix} graph={g}" for read in a.reads
                for g in ([0, 1] if a.graph and not a.suffix else [0])]
        if all("ids" in out.get(k, {}) for k in keys):              # resume: no prefill for a finished length
            continue
        x = torch.tensor(ids[:T - a.suffix], device=DEV)
        suf = ids[T - a.suffix:T]
        snap = R.prefill(x, chunk=1024, extra=a.suffix + a.max_new + 16)
        for read in a.reads:
            for graph in ([False, True] if a.graph and not a.suffix else [False]):
                key = f"{os.path.basename(md)} {read} T={T} suffix={a.suffix} graph={int(graph)}"
                if "ids" in out.get(key, {}):                # resume: finished items are kept, errors are retried
                    print(key, "done earlier, skipped", flush=True)
                    continue
                try:
                    if a.impl == "paper":
                        # its generate() returns decode(token ids): capture the ids instead of the text
                        EB.GRAPH, R.gd = graph, None
                        R.tok.decode = lambda t, **kw: list(t)
                        try:
                            got = EB.generate(R, read, snap, suf, a.max_new, stops)[0]
                        finally:
                            R.tok.decode = decode
                    else:
                        R.gd = None
                        got = generate(R, read, snap, suf, a.max_new, stops, graph=graph)
                    out[key] = dict(ids=got)
                    print(key, len(got), "tokens", got[:8], flush=True)
                except Exception as e:                      # recorded, not hidden
                    out[key] = dict(error=f"{type(e).__name__}: {e}"[:300])
                    print(key, "ERROR", out[key]["error"], flush=True)
                json.dump(out, open(a.out + ".tmp", "w"))
                os.replace(a.out + ".tmp", a.out)
        del snap
        torch.cuda.empty_cache()
    if a.device == "cuda":
        print(f"peak GPU {torch.cuda.max_memory_allocated() / 2**20:.0f} MiB", flush=True)


def compare(a):
    p, h = json.load(open(a.a)), json.load(open(a.b))
    for al in a.alias or []:                        # b's read X compared with a's read Y ("X=Y")
        x, y = al.split("=")
        for k in list(h):
            if f" {x} " in k:
                h[k.replace(f" {x} ", f" {y} ")] = h.pop(k)
    if a.only_b:
        p = {k: v for k, v in p.items() if k in h}
    for key in sorted(set(p) | set(h)):
        x, y = p.get(key, {}), h.get(key, {})
        if "ids" not in x or "ids" not in y:
            print(f"{key}: missing / error: {x.get('error')} | {y.get('error')}")
            continue
        i, j = x["ids"], y["ids"]
        first = next((n for n, (s, t) in enumerate(zip(i, j)) if s != t), None)
        if first is None and len(i) != len(j):
            first = min(len(i), len(j))
        print(f"{key}: {len(i)} vs {len(j)} tokens, " + ("identical" if first is None else f"DIFFER from token {first}"))


ap = argparse.ArgumentParser()
sub = ap.add_subparsers(dest="cmd", required=True)
r = sub.add_parser("run")
r.add_argument("--impl", choices=["paper", "hgrt"], required=True)
r.add_argument("--paper", help="copy of the FoveaKV paper repository (impl=paper)")
r.add_argument("--model", required=True)
r.add_argument("--reads", nargs="+", default=["bf16", "dyn10"])
r.add_argument("--T", type=int, nargs="+", default=[3000])
r.add_argument("--suffix", type=int, default=0)
r.add_argument("--max-new", type=int, default=64)
r.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
r.add_argument("--threads", type=int, default=2, help="CPU threads (shared machine)")
r.add_argument("--graph", action="store_true", help="also run the CUDA-graph decode")
r.add_argument("--out", required=True)
c = sub.add_parser("compare")
c.add_argument("a")
c.add_argument("b")
c.add_argument("--alias", nargs="*", help="READ_B=READ_A: compare b's READ_B records with a's READ_A records")
c.add_argument("--only-b", action="store_true", help="only the keys present in b")
a = ap.parse_args()
run(a) if a.cmd == "run" else compare(a)
