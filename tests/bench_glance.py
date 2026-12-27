"""Serving reads A/B on real Qwen Code turns: the server's engine with FoveaKV alone (dense4 prefill, fp16 1 / rms: the
default before 2026-12-24), with Glance + FoveaKV (compressed Glance prefill, fp32 1 / rms, the checkpoint's code: CB4
2+2 for Mercurius-0.5; the new default; glance6: CB6 2+2+2) and
the exact cache (reference for greedy agreement; short contexts only). Arms run one after another in one process
(engine freed in between). Per arm: the first request's prompt fed (fresh, timed) or loaded (save mode's state), then
for each turn the greedy reply (k="auto" MTP + prompt lookup, HGRT_PLD), then the next logged request's prompt fed
(rollback to the prompt end + extension: the harness's reply and the tool result), timed.
    python tests/bench_glance.py save ARM DIR PAYLOAD          # fresh prefill -> engine state + meta in DIR
    python tests/bench_glance.py run ARMS PAYLOAD TURNS n [ARM=DIR ...]
ARMS: comma list of exact | fovea | glance (server default: memory mode, 4-bit summaries) | glance6 | glance_z | glance_c | glance_c4 | glance_m32. OUT=jsonl appends one line per arm (skipped when present)."""
import gc, glob, json, os, re, sys, time
import torch
from transformers import AutoTokenizer
from hgrt.mercurius_packed import PackedMercuriusEngine
from hgrt.serve import session as S

CK = os.environ["HGRT_MERCURIUS05"]
tok = AutoTokenizer.from_pretrained(CK)
stop = {tok.convert_tokens_to_ids("<|im_end|>"), tok.convert_tokens_to_ids("<|endoftext|>")}


def load_req(path):
    d = json.load(open(path))
    d = d.get("request", d)
    for m in d["messages"]:
        for tc in m.get("tool_calls") or []:
            if isinstance(tc["function"].get("arguments"), str):
                a = tc["function"]["arguments"]
                tc["function"]["arguments"] = json.loads(a) if a.strip() else {}
    return tok(tok.apply_chat_template(d["messages"], tools=d.get("tools"), tokenize=False, add_generation_prompt=True),
               add_special_tokens=False).input_ids


def turn_path(pay, k):
    if "openai-logs" in pay:
        fs = sorted(glob.glob(os.path.join(os.path.dirname(pay), "*.json")))
        return fs[fs.index(pay) + k]
    m = re.match(r"(.*-)(\d+)(\.json)$", pay)
    return f"{m.group(1)}{int(m.group(2)) + k:0{len(m.group(2))}d}{m.group(3)}"


def rss_gib():
    for l in open("/proc/self/status"):
        if l.startswith("VmRSS"):
            return round(int(l.split()[1]) / 2**20, 3)


def engine(arm, P):
    if arm == "exact":
        tm = -(-(P + 16384) // 8192) * 8192
        e = PackedMercuriusEngine(CK, Tmax=tm, kv="exact", mtp=True, mtp_kv="foveakv")
    elif arm == "fovea":
        e = PackedMercuriusEngine(CK, Tmax=262144, kv="foveakv", mtp=True, mtp_kv="foveakv", fovea_prefill="dense4", glance=False)
    else:
        # glance: the server default (memory mode, 4-bit summaries); glance_c: compute + fp32 summaries (as trained);
        # glance_c4: compute + 4-bit; glance_m32: memory + fp32
        # glance6: the server default with the 2+2+2 code (CB6, --kv-depth 2+2+2); the others use the checkpoint's code
        # (Mercurius-0.5: CB4, 2+2)
        # glance_z: the server default with the old spec calibration (HGRT_GLANCE_CALIB=zero: all pages selected)
        g = {"glance": ("memory", 4), "glance6": ("memory", 4), "glance_z": ("memory", 4), "glance_c": ("compute", 32),
             "glance_c4": ("compute", 4), "glance_m32": ("memory", 32)}[arm]
        g = {"mode": g[0], "summary_bits": g[1], }
        tm = 131072 if arm == "glance_c" else 262144              # compute + fp32 summaries: OOM at 256K on 6 GB
        e = PackedMercuriusEngine(CK, Tmax=tm, kv="foveakv", mtp=True, mtp_kv="foveakv", glance=g,
                                  fovea_code="2+2+2" if arm == "glance6" else None,
                                  fovea_prefill="compressed", fovea_ir="fp32")
    old = os.environ.get("HGRT_GLANCE_CALIB")
    if arm == "glance_z":
        os.environ["HGRT_GLANCE_CALIB"] = "zero"
    e.capture(ks=(0, 1, 2, 3), extra=S.PLD)
    if arm == "glance_z":
        os.environ.pop("HGRT_GLANCE_CALIB") if old is None else os.environ.__setitem__("HGRT_GLANCE_CALIB", old)
    return e


G = dict(temperature=0.0, top_p=1.0, top_k=0, min_p=0.0, presence_penalty=0.0)
mode = sys.argv[1]
if mode == "save":
    arm, D, PAY = sys.argv[2:5]
    ids = load_req(PAY)
    e = engine(arm, len(ids))
    s = S.Session(e)
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize(); t = time.time()
    lg = s.feed(ids).clone(); torch.cuda.synchronize(); dt = time.time() - t
    peak = torch.cuda.max_memory_allocated() / 2**30
    os.makedirs(D, exist_ok=True)
    e.save_state(D)
    snap = s.states[len(ids)]
    torch.save({"logits": lg.cpu(), "hn": e.hn[:1].cpu(), "f_enc": s.f_enc, "P": len(ids), "prefill_s": dt,
                "prefill_peak_GiB": peak, "g": snap.get("g")}, os.path.join(D, "meta.pt"))
    print("SAVED", json.dumps({"arm": arm, "P": len(ids), "prefill_s": round(dt, 1), "prefill_tok_s": round(len(ids) / dt, 1),
                               "prefill_peak_GiB": round(peak, 3)}), flush=True)
    sys.exit(0)

arms, PAY, TURNS, n = sys.argv[2].split(","), sys.argv[3], int(sys.argv[4]), int(sys.argv[5])
dirs = dict(a.split("=", 1) for a in sys.argv[6:])
prompts = [load_req(PAY)] + [load_req(turn_path(PAY, k)) for k in range(1, TURNS)]
P = len(prompts[0])
OUT = os.environ.get("OUT")
done = {}
if OUT and os.path.exists(OUT):
    for j in map(json.loads, open(OUT)):
        if j["P"] == P and j["turns"] == TURNS and j["n"] == n and j.get("reps", 1) == int(os.environ.get("REPS", "1")) \
                and j.get("tag") == os.environ.get("TAG"):                     # TAG: a new series of the same arms
            done[j["arm"]] = j
for arm in arms:
    if arm in done:
        continue
    torch.cuda.reset_peak_memory_stats()
    e = engine(arm, P)
    s = S.Session(e)
    pers = torch.cuda.memory_allocated() / 2**30
    r = {"arm": arm, "code": (e.glance or {}).get("code"), "P": P, "turns": TURNS, "n": n, "reps": int(os.environ.get("REPS", "1")), "tag": os.environ.get("TAG"), "persistent_GiB": round(pers, 3), "pld": S.PLD}
    torch.cuda.synchronize(); t = time.time()
    if arm in dirs:
        D = dirs[arm]
        meta = torch.load(os.path.join(D, "meta.pt"))
        assert meta["P"] == P
        e.load_state(D)
        s.tokens, s.f_enc, s.last_hn, s.mtp_pend = list(prompts[0]), meta["f_enc"], meta["hn"].cuda(), None
        if s.glance:
            for d, (nsum, clu) in zip([d for d in e.layers if d["kind"] == "mla"], meta["g"]):
                assert int(d["g_nsum"]) == nsum
        s.states = {P: s._snap()}
        s.states[P]["logits"] = meta["logits"]
        lg = meta["logits"].cuda().clone()
        r.update(prefill_s=round(meta["prefill_s"], 1), prefill_from="saved state (own process)",
                 prefill_peak_GiB=round(meta["prefill_peak_GiB"], 3))
    else:
        lg = s.feed(prompts[0]).clone()
        torch.cuda.synchronize()
        r.update(prefill_s=round(time.time() - t, 1), prefill_from="this process",
                 prefill_peak_GiB=round(torch.cuda.max_memory_allocated() / 2**30, 3))
    r["prefill_tok_s"] = round(P / r["prefill_s"], 1)
    REPS = int(os.environ.get("REPS", "1"))       # > 1: the turns again from the first prompt's state (logit hit);
    first_rep = None                              # the last rep is reported (Triton JIT / autotune warm), the first too
    for rep in range(REPS):
        if rep > 0:
            first_rep = [{k_: x.get(k_) for k_ in ("ext_s", "dec_tok_s")} for x in turns]
            lg = s.feed(prompts[0]).clone()
        turns, toks = [], []
        for k in range(TURNS):
            if k > 0:
                st0 = dict(s.stats)
                torch.cuda.synchronize(); t = time.time()
                lg = s.feed(prompts[k]).clone()
                torch.cuda.synchronize(); te = time.time() - t
                ext = s.stats["prefilled"] - st0["prefilled"]
            torch.cuda.synchronize(); t = time.time()
            out, fin, st = s.decode(lg, G, n, stop, k="auto")
            torch.cuda.synchronize(); td = time.time() - t
            tr = {"ctx": len(prompts[k]), "dec_n": len(out), "dec_tok_s": round(len(out) / td, 2),
                  "accepted": st.get("accepted"), "drafted": st.get("drafted"), "pld": st.get("pld")}
            if k > 0:
                tr.update(ext_tokens=ext, ext_s=round(te, 3), ext_tok_s=round(ext / te, 1))
            turns.append(tr); toks.append(out)
    r["first_rep"] = first_rep
    if os.environ.get("PROF"):                     # one more reply of the first turn, profiled: top kernels
        from torch.profiler import profile, ProfilerActivity
        lg = s.feed(prompts[0]).clone()
        with profile(activities=[ProfilerActivity.CUDA]) as prof:
            out, _, _ = s.decode(lg, G, min(n, 256), stop, k="auto")
            torch.cuda.synchronize()
        ka = sorted(prof.key_averages(), key=lambda x: -x.device_time_total)
        tot = sum(x.self_device_time_total for x in ka)
        r["prof"] = {"tokens": len(out), "gpu_s": round(tot / 1e6, 3),
                     "top": [[x.key[:60], round(x.self_device_time_total / 1e6, 3), x.count] for x in ka[:14]]}
        if TURNS > 1:                              # the first turn's extension, profiled
            s.feed(prompts[0])
            with profile(activities=[ProfilerActivity.CUDA]) as prof:
                s.feed(prompts[1])
                torch.cuda.synchronize()
            ka = sorted(prof.key_averages(), key=lambda x: -x.device_time_total)
            tot = sum(x.self_device_time_total for x in ka)
            r["prof_ext"] = {"tokens": len(prompts[1]) - len(prompts[0]), "gpu_s": round(tot / 1e6, 3),
                             "top": [[x.key[:60], round(x.self_device_time_total / 1e6, 3), x.count] for x in ka[:14]]}
    if getattr(e, "_vab", None):                  # calibrated verification cost of M rows at this context (ms)
        r["vcost_ms"] = [round(e.vcost(M, P) * 1e3, 1) for M in sorted(e._vab)]
    r["turns_detail"] = turns
    r["tokens"] = toks
    dn = sum(x["dec_n"] for x in turns)
    r["dec_tok_s"] = round(dn / sum(x["dec_n"] / x["dec_tok_s"] for x in turns), 2)
    ex = [x for x in turns if "ext_s" in x]
    if ex:
        r["ext_tok_s"] = round(sum(x["ext_tokens"] for x in ex) / sum(x["ext_s"] for x in ex), 1)
    r["peak_GiB"] = round(torch.cuda.max_memory_allocated() / 2**30, 3)
    r["reserved_GiB"] = round(torch.cuda.memory_reserved() / 2**30, 3)
    r["host_rss_GiB"] = rss_gib()
    print("ARM", json.dumps({k_: v for k_, v in r.items() if k_ != "tokens"}), flush=True)
    if OUT:
        open(OUT, "a").write(json.dumps(r) + "\n")
    done[arm] = r
    s.states.clear()
    del s, e, lg
    gc.collect(); torch.cuda.synchronize(); torch.cuda.empty_cache()
    print("freed: allocated GiB", round(torch.cuda.memory_allocated() / 2**30, 3), flush=True)

# greedy agreement against the exact arm (or the first arm), per turn
ref = done.get("exact") or done.get(arms[0])
for arm, r in done.items():
    if r is ref:
        continue
    agree = []
    for a, b in zip(ref["tokens"], r["tokens"]):
        m = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))
        agree.append({"same": a == b, "first_diff": m, "len_ref": len(a), "len": len(b)})
    print("AGREE", arm, "vs", ref["arm"], json.dumps(agree), flush=True)
for arm, r in done.items():
    for k, o in enumerate(r["tokens"]):
        print("TEXT", arm, k, repr(tok.decode(o)[:160]))
