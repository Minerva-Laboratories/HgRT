"""hgrt.serve.Session with the FoveaKV cache (Mercurius-0.5) on a real agent conversation.
    mode exact  : exact-cache reference (one-shot prefill), next-token logits at the prompt end + 32 greedy tokens
    mode fovea  : FoveaKV, Tmax 262144:
        A one-shot compressed prefill (engine.prefill + calibrate_fovea), B session fed at a PF_CHUNK boundary then
        the rest (must equal A), C session fed to an unaligned point, decoded 20 tokens of the prompt one by one, then
        the rest (a continuation from an unaligned position: close to A), D rollback: depart inside, come back (== C path
        state at the save point); each against the exact reference (top-1 of the 32 greedy tokens, logit error).
    HGRT_MERCURIUS05=... HGRT_TEST_PAYLOAD=chat.json python tests/test_serve_fovea.py exact|fovea|glance N OUT.pt  (glance: FoveaKV + Glance compute)
"""
import json, os, sys, time
import torch
from transformers import AutoTokenizer
from hgrt.mercurius_packed import PackedMercuriusEngine
from hgrt.serve.session import Session

CK = os.environ["HGRT_MERCURIUS05"]
mode, N, out = sys.argv[1], int(sys.argv[2]), sys.argv[3]
PAY = os.environ["HGRT_TEST_PAYLOAD"]                        # a chat request (JSON: messages, tools)
tok = AutoTokenizer.from_pretrained(CK)
b = json.load(open(PAY))
for m in b["messages"]:
    for tc in m.get("tool_calls") or []:
        if isinstance(tc["function"].get("arguments"), str):
            tc["function"]["arguments"] = json.loads(tc["function"]["arguments"])
text = tok.apply_chat_template(b["messages"], tools=b["tools"], tokenize=False, add_generation_prompt=True)
ids = tok(text, add_special_tokens=False).input_ids[:N]
G = 32
res = {"N": len(ids)}


def greedy(lg, stepf):
    o = [int(torch.argmax(lg))]
    for _ in range(G - 1):
        o.append(int(torch.argmax(stepf(o[-1]))))
    return o


if mode == "exact":
    e = PackedMercuriusEngine(CK, Tmax=N + G + 64, kv="exact", mtp=False); e.capture(ks=(0,))
    s = Session(e)
    t = time.time(); lg = s.feed(ids).clone(); res["t_prefill"] = time.time() - t
    res["logits"] = lg.cpu(); res["greedy"] = greedy(lg, s.step)
else:
    e = PackedMercuriusEngine(CK, Tmax=262144, kv="foveakv", mtp=False, glance=True if mode == "glance" else False,
                              fovea_prefill="dense4" if mode == "dense4" else None)
    e.capture(ks=(0,))
    torch.cuda.reset_peak_memory_stats()
    # A: one-shot
    e.reset(); t = time.time(); e.prefill(ids); e.calibrate_fovea(); res["t_prefill"] = time.time() - t
    lgA = e.logits[0].clone()
    def st(x):
        return e.step(x)
    res["A"] = {"logits": lgA.cpu(), "greedy": greedy(lgA, st)}
    # B: aligned split
    s = Session(e)
    s.feed(ids[:16384]); lgB = s.feed(ids).clone()
    res["B"] = {"logits": lgB.cpu(), "greedy": greedy(lgB, s.step), "maxdiff_vs_A": (lgB - lgA).abs().max().item()}
    # C: unaligned + decode-fed tokens
    s = Session(e)
    s.feed(ids[:15000])
    for x in ids[15000:15020]:
        s.step(x)
    t = time.time(); lgC = s.feed(ids).clone(); res["t_feed_C"] = time.time() - t
    res["C"] = {"logits": lgC.cpu(), "greedy": greedy(lgC, s.step), "stats": dict(s.stats)}
    # D: rollback: depart inside the cache (to a state saved inside the prefill), come back
    s.feed(ids[:len(ids) - 3000] + tok("an unrelated ending", add_special_tokens=False).input_ids)
    lgD = s.feed(ids).clone()
    res["D"] = {"logits": lgD.cpu(), "greedy": greedy(lgD, s.step), "stats": dict(s.stats)}
    res["peak_GiB"] = torch.cuda.max_memory_allocated() / 2**30
torch.save(res, out)
print({k: v for k, v in res.items() if not isinstance(v, (dict, torch.Tensor))})

if mode == "fovea" and s.replay_prefill:
    for case in ("B", "C", "D"):
        torch.testing.assert_close(res[case]["logits"], res["A"]["logits"], rtol=0, atol=0)
        assert res[case]["greedy"] == res["A"]["greedy"], case
