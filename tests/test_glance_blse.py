"""A Glance decode kernel option, new (default) vs old: OPT=blse (default): glance_blse2_k (HGRT_GLANCE_BLSE_K=2) vs
glance_blse_k (1); OPT=rank: glance_rank_k's grid by the expected slot count vs by Tmax (HGRT_GLANCE_RANK_GRID). In decode: the server's Glance engine (memory mode,
4-bit summaries, the checkpoint's code) through Session on a real prompt; per kernel, from the same prompt-end state:
the logits of every greedy k=0 step, the base-lse scratch after the last step, and the greedy k="auto" reply ->
bit-identical; k=0 tok/s (second pass of each kernel, warm graphs).
    HGRT_MERCURIUS05=... python tests/test_glance_blse.py [N] [n]"""
import json, os, sys, time
import torch
from transformers import AutoTokenizer
from hgrt.mercurius_packed import PackedMercuriusEngine
from hgrt.glance_mla import gext
from hgrt.serve.session import Session, PLD

CK = os.environ["HGRT_MERCURIUS05"]
N = int(sys.argv[1]) if len(sys.argv) > 1 else 20000
n = int(sys.argv[2]) if len(sys.argv) > 2 else 64
PAY = os.environ["HGRT_TEST_PAYLOAD"]
tok = AutoTokenizer.from_pretrained(CK)
b = json.load(open(PAY))
for m in b["messages"]:
    for tc in m.get("tool_calls") or []:
        if isinstance(tc["function"].get("arguments"), str):
            tc["function"]["arguments"] = json.loads(tc["function"]["arguments"])
ids = tok(tok.apply_chat_template(b["messages"], tools=b["tools"], tokenize=False, add_generation_prompt=True),
          add_special_tokens=False).input_ids[:N]
stop = {tok.convert_tokens_to_ids("<|im_end|>"), tok.convert_tokens_to_ids("<|endoftext|>")}
G = dict(temperature=0.0, top_p=1.0, top_k=0, min_p=0.0, presence_penalty=0.0)
e = PackedMercuriusEngine(CK, Tmax=int(os.environ.get("TMAX", 65536)), kv="foveakv", mtp=True, mtp_kv="foveakv",
                          glance={"mode": "memory", "summary_bits": 4}, fovea_prefill="compressed", fovea_ir="fp32")
e.capture(ks=(0, 1, 2, 3), extra=PLD)
s = Session(e)
lg0 = s.feed(ids).clone()
res = {}
OPT = os.environ.get("OPT", "blse")
setk = {"blse": lambda k: gext().glance_set_blse_kernel(k), "rank": lambda k: gext().glance_set_rank_grid(k - 1)}[OPT]
for kern in (1, 2, 1, 2):                         # 1 = old, 2 = new; twice each: the second pass is reported (warm graphs)
    setk(kern)
    e.graphs = {}                                 # recapture with the selected kernel
    lg = s.feed(ids).clone()
    assert torch.equal(lg, lg0)
    x, steps = int(lg.argmax()), []
    torch.cuda.synchronize(); t = time.time()
    for _ in range(n):
        l2 = s.step(x)
        steps.append(l2.clone())
        x = int(l2.argmax())
    torch.cuda.synchronize(); dt = time.time() - t
    blse = e.g_blse.clone()
    lg = s.feed(ids).clone()
    out, _, st = s.decode(lg, G, n, stop, k="auto")
    res[kern] = {"steps": steps, "blse": blse, "auto": out, "k0_tok_s": round(n / dt, 2)}
a, c = res[1], res[2]
eq_steps = all(torch.equal(x, y) for x, y in zip(a["steps"], c["steps"]))
r = {"opt": OPT, "N": len(ids), "n": n, "code": e.fovea["code"], "k0_logits_equal_every_step": eq_steps,
     "blse_equal": torch.equal(a["blse"], c["blse"]), "auto_same_tokens": a["auto"] == c["auto"],
     "k0_tok_s": {"old": a["k0_tok_s"], "new": c["k0_tok_s"]},
     "max_abs_step": max(float((x - y).abs().max()) for x, y in zip(a["steps"], c["steps"])),
     "peak_GiB": round(torch.cuda.max_memory_allocated() / 2**30, 3)}
print(json.dumps(r))
print("PASS" if eq_steps and r["blse_equal"] and r["auto_same_tokens"] else "FAIL")
