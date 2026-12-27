"""hgrt.serve.Session branch records and saved prompt logits (the server's configuration: FoveaKV designed read,
dense4 prefill, MTP FoveaKV cache), on a real agent prompt:
  1. retry: the same prompt again after a reply -> no prefill, logits bit-identical to the first feed;
  2. branch: feed X (+ reply), then a prompt departing early (rollback far back, long re-prefill), then X + reply + a
     new turn -> resumes on the abandoned branch (branch_hits 1, prefill = only the new turn) and the logits and the
     greedy continuation are bit-identical to a session that never left X;
  3. off (branch_mb 0): the same sequence re-prefills from the far state; memory of the records reported.
    HGRT_MERCURIUS05=/path python tests/test_serve_branches.py [payload.json] [Tmax]
"""
import json, os, sys, time
import torch
from transformers import AutoTokenizer
from hgrt.mercurius_packed import PackedMercuriusEngine
from hgrt.serve.session import Session

CK = os.environ["HGRT_MERCURIUS05"]
PAY = sys.argv[1] if len(sys.argv) > 1 else os.environ["HGRT_TEST_PAYLOAD"]
TMAX = int(sys.argv[2]) if len(sys.argv) > 2 else 65536
NX = int(os.environ.get("NX", "24000"))
tok = AutoTokenizer.from_pretrained(CK)
b = json.load(open(PAY))
for m in b["messages"]:
    for tc in m.get("tool_calls") or []:
        if isinstance(tc["function"].get("arguments"), str):
            tc["function"]["arguments"] = json.loads(tc["function"]["arguments"])
text = tok.apply_chat_template(b["messages"], tools=b["tools"], add_generation_prompt=True, tokenize=False)
ids = tok(text, add_special_tokens=False).input_ids
X = ids[:NX]
more = tok("\n<|im_end|>\n<|im_start|>user\n<tool_response>\nok\n</tool_response><|im_end|>\n<|im_start|>assistant\n<think>\n",
           add_special_tokens=False).input_ids
alt = tok("Something else entirely, said differently.", add_special_tokens=False).input_ids
B = X[:NX // 3] + alt + X[NX // 3:NX // 3 + 3000]
print("X", len(X), "B departs at", NX // 3, flush=True)
e = PackedMercuriusEngine(CK, Tmax=TMAX, kv="foveakv", mtp=True, fovea_prefill="dense4", mtp_kv="foveakv", glance=False)
e.capture(ks=(0, 1, 2, 3))
G = dict(temperature=0.0, top_p=1.0, top_k=0, min_p=0.0, presence_penalty=0.0)
N = 32
res = {}


def greedy(s, lg, n=N):
    out, _, _ = s.decode(lg.clone(), G, n, set(), k="auto")
    return out


def tm(f):
    torch.cuda.synchronize(); t = time.time(); r = f(); torch.cuda.synchronize(); return r, round(time.time() - t, 3)


# reference: X, reply, X + reply + more (never leaves X)
s = Session(e, branch_mb=0)
lgX = s.feed(X).clone()
rep = greedy(s, lgX)
X2 = X + rep + more
lg_ref, _ = tm(lambda: s.feed(X2).clone())
cont_ref = greedy(s, lg_ref)
# 1. retry: X2 again after its reply -> saved logits
lg_retry, t_retry = tm(lambda: s.feed(X2).clone())
cont_retry = greedy(s, lg_retry)
res["retry"] = {"logits_identical": torch.equal(lg_retry, lg_ref), "same_tokens": cont_retry == cont_ref,
                "s": t_retry, "logit_hits": s.stats["logit_hits"]}
print("retry", res["retry"], flush=True)
for mb in (1536, 0):
    s = Session(e, branch_mb=mb)
    lg = s.feed(X).clone()
    assert torch.equal(lg, lgX)
    assert greedy(s, lg) == rep
    s.feed(X2)
    s.decode(s.e.logits[0].clone(), G, 8, set(), k="auto")
    st0 = dict(s.stats)
    _, tB = tm(lambda: s.feed(B))
    greedy(s, s.e.logits[0], 8)
    pf0 = s.stats["prefilled"]
    lg2, t2 = tm(lambda: s.feed(X2).clone())
    cont = greedy(s, lg2)
    r = {"feed_B_s": tB, "feed_back_s": t2, "prefilled_back": s.stats["prefilled"] - pf0,
         "branch_hits": s.stats["branch_hits"], "logits_identical": torch.equal(lg2, lg_ref),
         "max_abs_dlogit": float((lg2 - lg_ref).abs().max()), "same_tokens": cont == cont_ref,
         "record_MiB": [round(r_["bytes"] / 2**20, 1) for r_ in s.branches],
         "state_MiB": round(sum(sum(x.numel() * x.element_size() for x in (v if isinstance(v, (list, tuple)) else [v])
                                    if isinstance(x, torch.Tensor)) for st in s.states.values()
                                for v in [t for pair in st.get("gdn", []) for t in pair] + [t for pair in st.get("ring", []) for t in pair]) / 2**20 / max(1, len(s.states)), 1)}
    res[f"branch_mb{mb}"] = r
    print(f"branch_mb {mb}", r, flush=True)
print("peak GiB", round(torch.cuda.max_memory_allocated() / 2**30, 3))
ok = res["retry"]["logits_identical"] and res["branch_mb1536"]["logits_identical"] and res["branch_mb1536"]["same_tokens"] \
    and res["branch_mb1536"]["branch_hits"] == 1 and res["retry"]["same_tokens"]
print("PASS" if ok else "FAIL", json.dumps(res))
