"""where decode time goes at long context (FoveaKV dense4 + MTP): tok/s at k=0 and k=3, and a CUDA kernel profile of
the k=3 decode. HGRT_MERCURIUS05=... python tests/prof_decode.py PAYLOAD N OFFLOAD(1|0)"""
import json, os, sys, time
import torch
from transformers import AutoTokenizer
from hgrt.mercurius_packed import PackedMercuriusEngine
from hgrt.serve.session import Session

CK = os.environ["HGRT_MERCURIUS05"]
PAY, N, off = sys.argv[1], int(sys.argv[2]), bool(int(sys.argv[3]))
tok = AutoTokenizer.from_pretrained(CK)
b = json.load(open(PAY))
for m in b["messages"]:
    for tc in m.get("tool_calls") or []:
        if isinstance(tc["function"].get("arguments"), str):
            tc["function"]["arguments"] = json.loads(tc["function"]["arguments"])
text = tok.apply_chat_template(b["messages"], tools=b.get("tools"), tokenize=False, add_generation_prompt=True)
ids = tok(text, add_special_tokens=False).input_ids[:N]
stop = {tok.convert_tokens_to_ids("<|im_end|>")}
e = PackedMercuriusEngine(CK, Tmax=262144, kv="foveakv", mtp=True, fovea_prefill="dense4", fovea_offload=off,
                          mtp_kv=os.environ.get("MTP_KV", "bf16"))
e.capture(ks=(0, 1, 2, 3))
s = Session(e)
t = time.time(); s.feed(ids); print("N", len(ids), "offload", off, "prefill_s", round(time.time() - t, 1), flush=True)
G = dict(temperature=0.0, top_p=1.0, top_k=0, min_p=0.0, presence_penalty=0.0)
for k in (0, 3):
    lg = s.feed(ids).clone()
    torch.cuda.synchronize(); t = time.time()
    out, fin, st = s.decode(lg, G, 64, stop, k=k)
    torch.cuda.synchronize(); dt = time.time() - t
    print(f"k={k}: {len(out)} tok {len(out)/dt:.1f} tok/s", st, flush=True)
lg = s.feed(ids).clone()
from torch.profiler import profile, ProfilerActivity
with profile(activities=[ProfilerActivity.CUDA, ProfilerActivity.CPU]) as pr:
    out, fin, st = s.decode(lg, G, 32, stop, k=3)
    torch.cuda.synchronize()
print(pr.key_averages().table(sort_by="cuda_time_total", row_limit=18, max_name_column_width=60))
print("peak GiB", round(torch.cuda.max_memory_allocated() / 2**30, 2))
