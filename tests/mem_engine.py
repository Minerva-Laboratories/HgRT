"""VRAM / host memory of the server's engine at Tmax for one read configuration (one process per arm):
    python tests/mem_engine.py ARM [Tmax]   ARM: fovea | glance | glance_s4 | glance_mem | glance_mem_s4
allocated / reserved after construction and capture(ks 0..3, extra HGRT_PLD), device used (nvidia-smi), host RSS."""
import json, os, resource, subprocess, sys
import torch
from hgrt.mercurius_packed import PackedMercuriusEngine

CK = os.environ["HGRT_MERCURIUS05"]
arm = sys.argv[1]
Tmax = int(sys.argv[2]) if len(sys.argv) > 2 else 262144
kw = dict(kv="foveakv", mtp=True, mtp_kv="foveakv")
if arm == "fovea":
    kw.update(fovea_prefill="dense4", glance=False)
else:
    g = {"mode": "memory" if "mem" in arm else "compute", "summary_bits": 4 if arm.endswith("s4") else 32}
    kw.update(glance=g, fovea_prefill="compressed", fovea_ir="fp32")


def rss():
    for l in open("/proc/self/status"):
        if l.startswith("VmRSS"):
            return int(l.split()[1]) / 2**20
res = {"arm": arm, "Tmax": Tmax}
try:
    e = PackedMercuriusEngine(CK, Tmax=Tmax, **kw)
    torch.cuda.synchronize()
    res["alloc_GiB"] = round(torch.cuda.memory_allocated() / 2**30, 3)
    e.capture(ks=(0, 1, 2, 3), extra=int(os.environ.get("HGRT_PLD", "7")))
    torch.cuda.synchronize()
    res["alloc_after_capture_GiB"] = round(torch.cuda.memory_allocated() / 2**30, 3)
    res["reserved_GiB"] = round(torch.cuda.memory_reserved() / 2**30, 3)
    res["peak_GiB"] = round(torch.cuda.max_memory_allocated() / 2**30, 3)
    if len(sys.argv) > 3:                       # + a session prefill of a real prompt (payload / openai-log)
        import time
        from transformers import AutoTokenizer
        from hgrt.serve.session import Session
        tok = AutoTokenizer.from_pretrained(CK)
        d = json.load(open(sys.argv[3])); d = d.get("request", d)
        for m in d["messages"]:
            for tc in m.get("tool_calls") or []:
                if isinstance(tc["function"].get("arguments"), str):
                    a = tc["function"]["arguments"]; tc["function"]["arguments"] = json.loads(a) if a.strip() else {}
        ids = tok(tok.apply_chat_template(d["messages"], tools=d.get("tools"), tokenize=False, add_generation_prompt=True),
                  add_special_tokens=False).input_ids
        torch.cuda.reset_peak_memory_stats()
        s = Session(e)
        torch.cuda.synchronize(); t = time.time()
        s.feed(ids); torch.cuda.synchronize()
        res.update(prefill_tokens=len(ids), prefill_s=round(time.time() - t, 1),
                   prefill_peak_GiB=round(torch.cuda.max_memory_allocated() / 2**30, 3))
except torch.OutOfMemoryError as ex:
    res["oom"] = str(ex)[:200]
res["device_used_MiB"] = int(subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                                            capture_output=True, text=True).stdout.strip())
res["host_rss_GiB"] = round(rss(), 3)
res["host_maxrss_GiB"] = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20, 3)
print("MEM", json.dumps(res), flush=True)
