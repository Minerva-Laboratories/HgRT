"""hgrt.serve.Session.decode with MTP drafts (FoveaKV [+ Glance], Tmax 262144) on a real agent conversation:
greedy k=3 and k="auto" (DepthPolicy) == greedy k=0 (lossless); sampled k=3 / auto at the card's thinking preset: acceptance and speed vs k=0; peak memory.
    HGRT_MERCURIUS05=... HGRT_TEST_PAYLOAD=chat.json python tests/test_serve_spec.py N [glance|dense4]
"""
import json, os, sys, time
import torch
from transformers import AutoTokenizer
from hgrt.mercurius_packed import PackedMercuriusEngine
from hgrt.serve.session import Session

CK = os.environ["HGRT_MERCURIUS05"]
N, opt = int(sys.argv[1]), (sys.argv[2] if len(sys.argv) > 2 else "")
glance, pf = opt == "glance", ("dense4" if opt == "dense4" else None)
PAY = os.environ["HGRT_TEST_PAYLOAD"]                        # a chat request (JSON: messages, tools)
tok = AutoTokenizer.from_pretrained(CK)
b = json.load(open(PAY))
for m in b["messages"]:
    for tc in m.get("tool_calls") or []:
        if isinstance(tc["function"].get("arguments"), str):
            tc["function"]["arguments"] = json.loads(tc["function"]["arguments"])
text = tok.apply_chat_template(b["messages"], tools=b["tools"], tokenize=False, add_generation_prompt=True)
ids = tok(text, add_special_tokens=False).input_ids[:N]
stop = {tok.convert_tokens_to_ids("<|im_end|>"), tok.convert_tokens_to_ids("<|endoftext|>")}
K = 3
e = PackedMercuriusEngine(CK, Tmax=262144, kv="foveakv", mtp=True, glance={"mode": "memory", "summary_bits": 4} if glance else False, fovea_prefill=pf,   # the server default
                          mtp_kv=os.environ.get("MTP_KV", "bf16"))
e.capture(ks=tuple(range(K + 1)))
torch.cuda.reset_peak_memory_stats()
s = Session(e)
t = time.time(); s.feed(ids); tp = time.time() - t
G = dict(temperature=0.0, top_p=1.0, top_k=0, min_p=0.0, presence_penalty=0.0)
S = dict(temperature=0.6, top_p=0.95, top_k=20, min_p=0.0, presence_penalty=0.0)
res = {"N": len(ids), "prefill_s": round(tp, 1), "mtp_kv": os.environ.get("MTP_KV", "bf16")}
for name, par, k, n in (("greedy_k0", G, 0, 96), ("greedy_k3", G, K, 96), ("sample_k0", S, 0, 256), ("sample_k3", S, K, 256),
                         ("greedy_auto", G, "auto", 96), ("sample_auto", S, "auto", 256)):
    lg = s.feed(ids).clone()                         # back to the prompt end (rollback to the saved state)
    gen = torch.Generator(device="cuda"); gen.manual_seed(1)
    torch.cuda.synchronize(); t = time.time()
    out, fin, st = s.decode(lg, par, n, stop, generator=gen, k=k)
    torch.cuda.synchronize(); dt = time.time() - t
    res[name] = {"tokens": out, "n": len(out), "tok_s": round(len(out) / dt, 1), "finish": fin, **st}
res["lossless_greedy"] = res["greedy_k3"]["tokens"] == res["greedy_k0"]["tokens"]
res["lossless_greedy_auto"] = res["greedy_auto"]["tokens"] == res["greedy_k0"]["tokens"]
res["peak_GiB"] = round(torch.cuda.max_memory_allocated() / 2**30, 2)
if e.mtp.get("fkv") is not None:                    # observed log norms vs the fixed grid's [-8, 8)
    res["mtp_log_norm_range"] = {n: [round(float(a), 2), round(float(b), 2)] for n, (a, b) in e.mtp["fkv"].lg_seen.items()}
for k_, v in res.items():
    print(k_, {a: b for a, b in v.items() if a != "tokens"} if isinstance(v, dict) else v)
print("greedy text:", repr(tok.decode(res["greedy_k0"]["tokens"]))[:300])
