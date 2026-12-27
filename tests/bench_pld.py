"""Prompt-lookup drafts (Session pld, HGRT_PLD) vs MTP alone (k="auto") on a real agent turn: the payload's prompt
(ending with the generation prompt) fed, then greedy and sampled replies of n tokens per arm, from the same state
(rollback), one process. Arms: "mtp" (pld off), "mtpK" (MTP policy over 0 .. K drafts) and "pldK" (K lookup drafts at most). Greedy tokens must be equal.
    python tests/bench_pld.py save DIR PAYLOAD        # feed the payload's prompt once -> engine state in DIR
    python tests/bench_pld.py run DIR PAYLOAD n [arms]  # default arms mtp,pld7; OUT=jsonl appends one line per arm
"""
import json, os, sys, time
import torch
from transformers import AutoTokenizer
from hgrt.mercurius_packed import PackedMercuriusEngine
from hgrt.serve import session as S

CK = os.environ["HGRT_MERCURIUS05"]
mode, D, PAY = sys.argv[1], sys.argv[2], sys.argv[3]
tok = AutoTokenizer.from_pretrained(CK)
def load_req(path):
    """a harness payload (messages, tools) or a Qwen Code openai-log (its "request")"""
    d = json.load(open(path))
    d = d.get("request", d)
    for m in d["messages"]:
        for tc in m.get("tool_calls") or []:
            if isinstance(tc["function"].get("arguments"), str):
                a = tc["function"]["arguments"]
                tc["function"]["arguments"] = json.loads(a) if a.strip() else {}
    return d


b = load_req(PAY)
for m in b["messages"]:
    for tc in m.get("tool_calls") or []:
        if isinstance(tc["function"].get("arguments"), str):
            tc["function"]["arguments"] = json.loads(tc["function"]["arguments"])
ids = tok(tok.apply_chat_template(b["messages"], tools=b.get("tools"), tokenize=False, add_generation_prompt=True),
          add_special_tokens=False).input_ids
stop = {tok.convert_tokens_to_ids("<|im_end|>"), tok.convert_tokens_to_ids("<|endoftext|>")}
KP = 7
e = PackedMercuriusEngine(CK, Tmax=262144, kv="foveakv", mtp=True, fovea_prefill="dense4", mtp_kv="foveakv", glance=False)
e.capture(ks=(0, 1, 2, 3), extra=KP)
s = S.Session(e, branch_mb=0)
P = len(ids)
if mode == "save":
    t = time.time(); lg = s.feed(ids).clone(); torch.cuda.synchronize()
    e.save_state(D)
    torch.save({"logits": lg.cpu(), "hn": e.hn[:1].cpu(), "f_enc": s.f_enc, "P": P}, os.path.join(D, "pld.pt"))
    print("saved", P, "feed s", round(time.time() - t, 1), flush=True)
    sys.exit(0)
n = int(sys.argv[4])
arms = (sys.argv[5] if len(sys.argv) > 5 else "mtp,pld7").split(",")
TURNS = int(os.environ.get("TURNS", "6"))                 # this payload and the next TURNS - 1 (consecutive requests)
meta = torch.load(os.path.join(D, "pld.pt"))
assert meta["P"] == P
e.load_state(D)
lg0 = meta["logits"].cuda()


def turn_ids(k):
    """the prompt of the k-th request after PAY: payloads by consecutive numbering, openai-logs by sorted name"""
    import glob, re
    m = re.match(r"(.*-)(\d+)(\.json)$", PAY)
    if "openai-logs" in PAY:
        fs = sorted(glob.glob(os.path.join(os.path.dirname(PAY), "*.json")))
        path = fs[fs.index(PAY) + k]
    else:
        path = f"{m.group(1)}{int(m.group(2)) + k:0{len(m.group(2))}d}{m.group(3)}"
    bb = load_req(path)
    return tok(tok.apply_chat_template(bb["messages"], tools=bb.get("tools"), tokenize=False, add_generation_prompt=True),
               add_special_tokens=False).input_ids
prompts = [ids] + [turn_ids(k) for k in range(1, TURNS)]
OUT = os.environ.get("OUT")
done = set()
if OUT and os.path.exists(OUT):
    done = {(j["P"], j["arm"], j["sampling"], j.get("turns", 1)) for j in map(json.loads, open(OUT))}
pers = torch.cuda.memory_allocated() / 2**30
ref = {}
SAMP = {"greedy": dict(temperature=0.0, top_p=1.0, top_k=0, min_p=0.0, presence_penalty=0.0),
        "sampled": dict(temperature=0.6, top_p=0.95, top_k=20, min_p=0.0, presence_penalty=0.0)}
from hgrt.spec_policy import DepthPolicy
from hgrt.mercurius_packed import _vcost_fn
for samp, G in SAMP.items():
    if samp not in os.environ.get("SAMPLINGS", "greedy,sampled").split(","):
        continue
    for arm in arms:
        if (P, arm, samp, TURNS) in done:
            continue
        kp, km = 0, 3                                          # "pldK" lookup drafts, "mtpK" MTP policy 0 .. K; "+" joins
        for part in arm.split("+"):
            if part.startswith("pld"):
                kp = int(part[3:])
            elif part.startswith("mtp") and len(part) > 3:
                km = int(part[3:])
        e._policy = DepthPolicy(km, _vcost_fn(e._vab))
        s.pld = S.PromptLookup(kp) if kp else None
        for rep in range(2):                                   # warm-up, timed (learned stats carry over, as MTP's)
            s.tokens, s.f_enc, s.last_hn, s.mtp_pend = list(ids), meta["f_enc"], meta["hn"].cuda(), None
            e.load_state(D)                                    # the first prompt's state (engine) for every rep / arm
            s.states = {P: s._snap()}
            if s.pld is not None:
                s.pld.truncate(0)
            e.fovea_cache_inval(0)
            torch.cuda.reset_peak_memory_stats()
            gen = torch.Generator(device="cuda"); gen.manual_seed(1234)
            outs, dsec, st_all = [], 0.0, []
            for k, pr in enumerate(prompts):
                lg = lg0.clone() if k == 0 else s.feed(pr).clone()
                torch.cuda.synchronize(); t = time.time()
                out, fin, st = s.decode(lg, G, n, stop, generator=gen, k="auto")
                torch.cuda.synchronize(); dsec += time.time() - t
                outs.append(out); st_all.append(st)
        ref.setdefault(samp, outs)
        ntok = sum(len(o) for o in outs)
        tot = lambda key: sum(x.get(key, 0) for x in st_all)
        r = {"P": P, "arm": arm, "sampling": samp, "turns": TURNS, "n": ntok, "tok_s": round(ntok / dsec, 2),
             "s": round(dsec, 2), "blocks": tot("blocks"), "accepted": tot("accepted"), "drafted": tot("drafted"),
             "pld": [sum(x.get("pld", [0, 0, 0])[i] for x in st_all) for i in range(3)],
             "same_tokens_first_arm": outs == ref[samp], "peak_GiB": round(torch.cuda.max_memory_allocated() / 2**30, 3),
             "persistent_GiB": round(pers, 3), "dstep_ms": round((e._policy.dstep or 0) * 1e3, 2),
             "vcost_ms": [round(e._policy.vcost(M, P) * 1e3, 1) for M in range(1, KP + 2)]}
        print(r, flush=True)
        if OUT:
            open(OUT, "a").write(json.dumps(r) + "\n")
print("reply lengths:", {k: [len(o) for o in v] for k, v in ref.items()})
for k, v in ref.items():
    for o in v:
        print(k, repr(tok.decode(o)[:300]))
