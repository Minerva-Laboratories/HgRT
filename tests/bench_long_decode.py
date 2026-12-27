"""Long-context decode benchmark on a real agent conversation (FoveaKV designed read, refinement planes offloaded,
dense4 prefill, MTP FoveaKV cache: the server's configuration). One process: the Session is fed the first N tokens for
each N in order, and every fovea_codes_attn kernel version runs from the same state (A/B in place, same build).

    python tests/bench_long_decode.py run OUT.json N1 [N2 ...] [--ks 0,3,auto] [--n 64] [--kernel] [--vers 1,2]

run, per N: (1) --kernel: the FoveaKV decode attention (fovea_codes_attn, every MLA layer, the queries of a real
decode row / 4-row verification block) timed with CUDA events, per layer and summed, M = 1 and M = 4; (2) Session.decode
greedy for each k (64 tokens; k=0 = plain decoding), tokens / s and the emitted tokens (lossless checks compare them);
memory: allocated after the load (persistent) and the peak during the run (working + persistent).
"""
import json, os, sys, time
import torch

CK = os.environ["HGRT_MERCURIUS05"]
PAY = os.environ.get("BENCH_PAYLOAD") or os.environ["HGRT_TEST_PAYLOAD"]
KS = (0, 1, 2, 3)


def prompt_ids():
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(CK)
    b = json.load(open(PAY))
    for m in b["messages"]:
        for tc in m.get("tool_calls") or []:
            if isinstance(tc["function"].get("arguments"), str):
                tc["function"]["arguments"] = json.loads(tc["function"]["arguments"])
    text = tok.apply_chat_template(b["messages"], tools=b.get("tools"), tokenize=False, add_generation_prompt=True)
    ids = tok(text, add_special_tokens=False).input_ids
    stop = {tok.convert_tokens_to_ids("<|im_end|>"), tok.convert_tokens_to_ids("<|endoftext|>")}
    return ids, stop


def engine():
    from hgrt.mercurius_packed import PackedMercuriusEngine
    e = PackedMercuriusEngine(CK, Tmax=262144, kv="foveakv", mtp=True, fovea_prefill="dense4", mtp_kv="foveakv", glance=False)
    e.capture(ks=KS)                                   # (resets the engine: before any prefill / load)
    return e


def setv(e, v):
    """kernel arm: "1" / "2" = fovea_codes_attn version; suffix "s" = VRAM staging of the hot refinement rows (fovea_stage), "c" = staging + the hot-row store (fovea_cache)"""
    from hgrt.packed_kernels import ext
    if not hasattr(e, "_stg_all"):
        e._stg_all = e.f_stg
    v = str(v)
    ext().fovea_codes_version(int(v.rstrip("sc")))
    e.f_stg = e._stg_all if ("s" in v or "c" in v) else []
    for d in e.layers:                    # suffix c: + the hot-row store (engine built with HGRT_FOVEA_CACHE > 0)
        if "f_hc" in d or "_hc" in d:
            d["_hc"] = d.pop("f_hc", None) or d["_hc"]
            if "c" in v:
                d["f_hc"] = d["_hc"]
    if hasattr(e, "fovea_cache_inval"):
        e.fovea_cache_inval(0)            # every arm starts from an empty store


def kernel_bench(e, s, N, vers, reps=10):
    """fovea_codes_attn of every MLA layer with the queries of real rows at position N (M = 1, M = 4): the queries are
    recorded once (an eager run of the rows), then every kernel version runs on the same inputs -> per version the
    times and outputs."""
    from hgrt.packed_kernels import ext
    res = {}
    for M in (1, 4):
        rec = []
        orig = e._fovea_attend

        def hook(d, q_rope, q_lat, q_rr, q_lr, M_, olat):
            rec.append((d, q_rope.clone(), q_lat.clone(), q_rr.clone(), q_lr.clone()))
            return orig(d, q_rope, q_lat, q_rr, q_lr, M_, olat)
        e._fovea_attend = hook
        toks = s.tokens[-1:] + [s.tokens[-1]] * (M - 1)   # any tokens: the attention reads the cache below N
        e.pos.fill_(N - 1)                                 # rows N - 1 .. N + M - 2 (row N - 1 = the last prompt row again)
        e._run(toks, use_graph=False, slots=True)
        e._fovea_attend = orig
        olats = [torch.empty(M, 16, d["r"], device="cuda") for d, *_ in rec]   # contiguous (the kernel's layout)

        def call(i):
            d, qr, ql, qrr, qlr = rec[i]
            e._fovea_attend(d, qr, ql, qrr, qlr, M, olats[i])
            return olats[i]
        for vi, v in enumerate(vers):
            setv(e, v)
            outs = [call(i).clone() for i in range(len(rec))]
            torch.cuda.synchronize()
            per = []
            for i in range(len(rec)):                  # GPU time: reps calls in one CUDA graph (no host gaps)
                gr = torch.cuda.CUDAGraph()
                st_ = torch.cuda.Stream()
                st_.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(st_):
                    call(i)
                torch.cuda.current_stream().wait_stream(st_)
                with torch.cuda.graph(gr):
                    for _ in range(reps):
                        call(i)
                gr.replay()
                a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                a.record()
                gr.replay()
                b.record(); torch.cuda.synchronize()
                per.append(a.elapsed_time(b) / reps)
                del gr
            res[f"M{M}_v{v}_{vi}"] = {"ms_layers": [round(x, 3) for x in per], "ms_total": round(sum(per), 3)}
            res[f"M{M}_{vi}_out"] = outs
        res["ranks"] = [d["r"] for d, *_ in rec]
        for vi in range(1, len(vers)):
            a_, b_ = res[f"M{M}_0_out"], res[f"M{M}_{vi}_out"]
            res[f"M{M}_{vi}_v{vers[vi]}_bitident_v{vers[0]}"] = [torch.equal(a, b) for a, b in zip(a_, b_)]
            res[f"M{M}_{vi}_v{vers[vi]}_maxrel_v{vers[0]}"] = [float((a - b).abs().max() / a.abs().max()) for a, b in zip(a_, b_)]
        for vi in range(len(vers)):
            res.pop(f"M{M}_{vi}_out")
        s._rollback(N)
    return res


def run(out, Ns, ks, n, kern, vers):
    """one process: the Session is fed ids[:N] for each N in order (prefix reuse), and at each N every kernel version
    runs (ext().fovea_codes_version) from the same state (rollback to N): same build, same cache, A/B in place."""
    from hgrt.packed_kernels import ext
    from hgrt.serve.session import Session
    ids, stop = prompt_ids()
    e = engine()
    s = Session(e)
    G = dict(temperature=0.0, top_p=1.0, top_k=0, min_p=0.0, presence_penalty=0.0)
    allres = {"runs": {}}
    for N in Ns:
        N = min(N, len(ids))
        t = time.time(); lg0 = s.feed(ids[:N]).clone(); tf = time.time() - t
        torch.cuda.synchronize()
        if kern:
            kb = kernel_bench(e, s, N, vers)
            allres["runs"][f"{N}_kernel"] = kb
            print(N, "kernel", kb, flush=True)
        for v in vers:
            setv(e, v)
            e.graphs = {}                                                  # graphs hold the kernel they captured
            s._rollback(N)
            s.decode(lg0.clone(), G, 8, set(), k=3)                        # warm-up (graphs, allocator)
            torch.cuda.synchronize()
            res = {"N": N, "version": v, "feed_s": round(tf, 1), "persistent_GiB": round(torch.cuda.memory_allocated() / 2**30, 3)}
            torch.cuda.reset_peak_memory_stats()
            for k in ks:
                s._rollback(N)
                e.fovea_cache_inval(0)                                     # cold store for every k (arms with c)
                torch.cuda.synchronize(); t = time.time()
                toks, fin, st = s.decode(lg0.clone(), G, n, set(), k=(k if k == "auto" else int(k)))
                torch.cuda.synchronize(); dt = time.time() - t
                res[f"k{k}"] = {"tokens": toks, "n": len(toks), "tok_s": round(len(toks) / dt, 2), "s": round(dt, 3), **st}
                print(N, f"v{v}", f"k={k}", len(toks), "tok", round(len(toks) / dt, 2), "tok/s", st, flush=True)
            res["peak_GiB"] = round(torch.cuda.max_memory_allocated() / 2**30, 3)
            k0 = res.get("k0", {}).get("tokens")
            res["lossless_vs_k0"] = {str(k): res[f"k{k}"]["tokens"] == k0 for k in ks if k0 is not None}
            print(N, f"v{v}", "peak GiB", res["peak_GiB"], "lossless", res["lossless_vs_k0"], flush=True)
            allres["runs"][f"{N}_v{v}"] = res
            json.dump(allres, open(out, "w"), indent=1)
        s._rollback(N)


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[0] == "run":
        ks, n, kern, Ns, vers = ["0", "3"], 64, False, [], [1, 2]
        out, rest = a[1], a[2:]
        i = 0
        while i < len(rest):
            if rest[i] == "--ks":
                ks = rest[i + 1].split(","); i += 2
            elif rest[i] == "--n":
                n = int(rest[i + 1]); i += 2
            elif rest[i] == "--vers":
                vers = [x for x in rest[i + 1].split(",")]; i += 2
            elif rest[i] == "--kernel":
                kern = True; i += 1
            else:
                Ns.append(int(rest[i])); i += 1
        run(out, Ns, [k if k == "auto" else int(k) for k in ks], n, kern, vers)
