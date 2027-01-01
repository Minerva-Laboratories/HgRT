"""hgrt.serve.Session against the engine's own one-shot path (Mercurius-0.5, exact cache), on a real agent prompt (payload.json or HGRT_TEST_PAYLOAD):
  1. prefix reuse: feed(first part) then feed(whole) gives the same greedy continuation as engine.generate(whole, k=0),
     and next-token logits within bf16 chunking noise;
  2. rollback: a prompt that departs inside the cache goes back to a saved state and still matches;
  3. reply append: feeding prompt + reply + new turn reuses the whole prefix (no rollback).
    HGRT_MERCURIUS05=/path python tests/test_serve_session.py [payload.json]
"""
import json, os, sys, time
import torch
from transformers import AutoTokenizer
from hgrt.mercurius_packed import PackedMercuriusEngine
from hgrt.serve.session import Session

CK = os.environ["HGRT_MERCURIUS05"]
PAY = sys.argv[1] if len(sys.argv) > 1 else os.environ["HGRT_TEST_PAYLOAD"]     # a chat request (JSON: messages, tools)
tok = AutoTokenizer.from_pretrained(CK)
b = json.load(open(PAY))
for m in b["messages"]:
    for tc in m.get("tool_calls") or []:
        if isinstance(tc["function"].get("arguments"), str):
            tc["function"]["arguments"] = json.loads(tc["function"]["arguments"])
text = tok.apply_chat_template(b["messages"][:4], tools=b["tools"], add_generation_prompt=True, tokenize=False,
                               enable_thinking=True)
ids = tok(text, add_special_tokens=False).input_ids
print("prompt tokens", len(ids), flush=True)
e = PackedMercuriusEngine(CK, Tmax=16384, kv="exact", mtp=False)
e.capture(ks=(0,))
N = 48
t = time.time(); ref, _ = e.generate(ids, N, k=0); t_ref = time.time() - t
lg_ref = None
# one-shot logits at the prompt end, through the session (one feed)
s = Session(e)
lg1 = s.feed(ids).clone()
out1 = [int(torch.argmax(lg1))]
for _ in range(N - 1):
    out1.append(int(torch.argmax(s.step(out1[-1]))))
print("1 feed == generate:", out1 == ref, flush=True)
# 1. prefix reuse
s = Session(e)
s.feed(ids[:len(ids) // 2])
t = time.time(); lg2 = s.feed(ids).clone(); t_feed = time.time() - t
d = (lg2 - lg1).abs().max().item()
out2 = [int(torch.argmax(lg2))]
for _ in range(N - 1):
    out2.append(int(torch.argmax(s.step(out2[-1]))))
print(f"prefix reuse: same tokens {out2 == ref}, max|dlogit| {d:.4f}, top1 same {int(torch.argmax(lg2)) == int(torch.argmax(lg1))}, stats {s.stats}", flush=True)
# 3. reply append: prompt + generated reply + a tool turn re-fed: reuse everything up to the end of the reply
reply = out2
more = tok("\n<|im_end|>\n<|im_start|>user\n<tool_response>\nok\n</tool_response><|im_end|>\n<|im_start|>assistant\n<think>\n", add_special_tokens=False).input_ids
before = dict(s.stats)
# The final sampled token has not been consumed by step() yet.
expected = 1 + len(more)
s.feed(ids + reply + more)
assert s.stats["rollbacks"] == before["rollbacks"]
assert s.stats["prefilled"] - before["prefilled"] == expected
print(f"append: rollbacks {s.stats['rollbacks'] - before['rollbacks']} (want 0), prefilled {s.stats['prefilled'] - before['prefilled']} (want {expected})", flush=True)
# 2. rollback: depart inside the cache, then come back to the original prompt
s.feed(ids[:len(ids) - 300] + tok("something else entirely", add_special_tokens=False).input_ids)
lg3 = s.feed(ids).clone()
out3 = [int(torch.argmax(lg3))]
for _ in range(N - 1):
    out3.append(int(torch.argmax(s.step(out3[-1]))))
print(f"rollback: same tokens {out3 == ref}, stats {s.stats}", flush=True)
print("reference text:", repr(tok.decode(ref))[:300])
print(f"generate {t_ref:.1f}s for {len(ids)}+{N}; incremental feed of {len(ids) - len(ids)//2} tokens {t_feed:.1f}s")
ok = out1 == ref and out2 == ref and out3 == ref
print("PASS" if ok else "FAIL")
