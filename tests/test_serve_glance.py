"""hgrt.serve.Session with Glance + the checkpoint's FoveaKV code (the server's default read) on a real agent prompt, per Glance mode
(compute, memory; one engine after the other in one process), with MTP (FoveaKV cache) and prompt-lookup drafts:
  1. retry: the same prompt again restores its prompt-end state and logits (no prefill), same greedy reply;
  2. rollback: a prompt departing inside the cache, then the original prompt again: logits equal to the first feed's
     (bit-identical: the re-prefill runs the same chunks from a saved state), same greedy reply;
  3. state_io: save_state / load_state of the prompt end, logits of one more token equal;
  4. memory mode == compute mode (logits of the first feed, greedy reply).
    HGRT_MERCURIUS05=... python tests/test_serve_glance.py [N] [modes]"""
import gc, json, os, sys, tempfile, time
import torch
from transformers import AutoTokenizer
from hgrt.mercurius_packed import PackedMercuriusEngine
from hgrt.serve.session import Session, PLD

CK = os.environ["HGRT_MERCURIUS05"]
N = int(sys.argv[1]) if len(sys.argv) > 1 else 20000
modes = (sys.argv[2] if len(sys.argv) > 2 else "compute,memory,memory_s4").split(",")   # _s4: 4-bit summaries
PAY = os.environ["HGRT_TEST_PAYLOAD"]
tok = AutoTokenizer.from_pretrained(CK)
b = json.load(open(PAY))
for m in b["messages"]:
    for tc in m.get("tool_calls") or []:
        if isinstance(tc["function"].get("arguments"), str):
            tc["function"]["arguments"] = json.loads(tc["function"]["arguments"])
ids = tok(tok.apply_chat_template(b["messages"], tools=b["tools"], tokenize=False, add_generation_prompt=True),
          add_special_tokens=False).input_ids[:N]
other = tok("Something else entirely: list the files in the repository.", add_special_tokens=False).input_ids
stop = {tok.convert_tokens_to_ids("<|im_end|>"), tok.convert_tokens_to_ids("<|endoftext|>")}
G = dict(temperature=0.0, top_p=1.0, top_k=0, min_p=0.0, presence_penalty=0.0)
res, first = {}, {}
for mode in modes:
    torch.cuda.reset_peak_memory_stats()
    e = PackedMercuriusEngine(CK, Tmax=65536, kv="foveakv", mtp=True, mtp_kv="foveakv", glance={"mode": mode.split("_")[0], "summary_bits": 4 if mode.endswith("_s4") else 32},
                              fovea_prefill="compressed", fovea_ir="fp32")
    e.capture(ks=(0, 1, 2, 3), extra=PLD)
    s = Session(e)
    r = {}
    t = time.time(); lg = s.feed(ids).clone(); r["prefill_s"] = round(time.time() - t, 1)
    out, _, st = s.decode(lg, G, 48, stop, k="auto")
    first[mode] = (lg, out)
    lg2 = s.feed(ids).clone()                                    # 1. retry
    out2, _, _ = s.decode(lg2, G, 48, stop, k="auto")
    r["retry"] = {"logits_equal": torch.equal(lg, lg2), "same_tokens": out2 == out, "logit_hits": s.stats["logit_hits"]}
    cut = N // 2 + 77
    s.feed(ids[:cut] + other)                                    # 2. rollback, then back
    t = time.time(); lg3 = s.feed(ids).clone(); tb = time.time() - t
    out3, _, _ = s.decode(lg3, G, 48, stop, k="auto")
    r["rollback"] = {"logits_equal": torch.equal(lg, lg3), "max_abs": float((lg - lg3).abs().max()),
                     "same_tokens": out3 == out, "s": round(tb, 2), "rollbacks": s.stats["rollbacks"]}
    with tempfile.TemporaryDirectory(dir=os.environ.get("TMPDIR")) as D:   # 3. state_io at the prompt end
        s.feed(ids)
        e.save_state(D)
        x = out[0]
        lga = s.step(x).clone()
        s.feed(ids)
        e.load_state(D)
        e.fovea_cache_inval(0)
        lgb = s.step(x).clone()
        r["state_io"] = {"logits_equal": torch.equal(lga, lgb), "max_abs": float((lga - lgb).abs().max())}
    r["peak_GiB"] = round(torch.cuda.max_memory_allocated() / 2**30, 3)
    r["spec"] = {k_: st.get(k_) for k_ in ("blocks", "accepted", "drafted", "pld")}
    r["text"] = repr(tok.decode(out))[:160]
    res[mode] = r
    print(mode, json.dumps(r), flush=True)
    s.states.clear()
    del s, e, lg, lg2, lg3
    gc.collect(); torch.cuda.synchronize(); torch.cuda.empty_cache()
ok = all(v["retry"]["logits_equal"] and v["retry"]["same_tokens"] and v["rollback"]["same_tokens"]
         and v["state_io"]["logits_equal"] for v in res.values())
if "compute" in first and "memory" in first:
    (la, oa), (lb, ob) = first["compute"], first["memory"]
    res["memory_vs_compute"] = {"logits_equal": torch.equal(la, lb), "max_abs": float((la - lb).abs().max()), "same_tokens": oa == ob}
    print("memory_vs_compute", res["memory_vs_compute"])
    ok = ok and res["memory_vs_compute"]["same_tokens"]
print("PASS" if ok else "FAIL")
