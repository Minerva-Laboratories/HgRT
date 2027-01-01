"""Glance with the CB4 code (2+2, the server default for Mercurius-0.5) against the FoveaKV read's own encoder, one
process: the same prompt prefilled by a FoveaKV engine (fovea_offload False: 4-bit nibble codes on the GPU) and by a
Glance engine (compute mode, code cb4); the first MLA layer's cache rows depend only on the layers before it, so its
codes must be the same: 4-bit index per channel (Glance planes c << 2 | p2 vs the FoveaKV nibble), third plane 0,
gain codes and block means equal, for every encoded token (latent and RoPE key).
    HGRT_MERCURIUS05=... python tests/test_glance_cb4.py [N]"""
import gc, json, os, sys
import torch
from transformers import AutoTokenizer
from hgrt.mercurius_packed import PackedMercuriusEngine

CK = os.environ["HGRT_MERCURIUS05"]
N = int(sys.argv[1]) if len(sys.argv) > 1 else 8192
PAY = os.environ.get("HGRT_TEST_PAYLOAD", "")
tok = AutoTokenizer.from_pretrained(CK)
if os.path.exists(PAY):
    b = json.load(open(PAY))
    for m in b["messages"]:
        for tc in m.get("tool_calls") or []:
            if isinstance(tc["function"].get("arguments"), str):
                tc["function"]["arguments"] = json.loads(tc["function"]["arguments"])
    ids = tok(tok.apply_chat_template(b["messages"], tools=b["tools"], tokenize=False, add_generation_prompt=True),
              add_special_tokens=False).input_ids[:N]
else:                     # (no payload on this machine: the first N tokens of a PG-19 book, $HGRT_DATA)
    ids = tok(open(os.path.join(os.environ["HGRT_DATA"], "pg19_262144", "pg19_00.txt")).read(N * 6),
              add_special_tokens=False).input_ids[:N]
un2 = lambda x: torch.stack([(x.long() >> (2 * i)) & 3 for i in range(4)], -1).reshape(x.shape[0], -1)
un4 = lambda x: torch.stack([x.long() & 15, (x.long() >> 4) & 15], -1).reshape(x.shape[0], -1)
got = {}
for arm in ("fovea", "glance"):
    kw = dict(glance=False, fovea_offload=False) if arm == "fovea" else dict(glance={"mode": "compute"}, fovea_code="2+2")
    e = PackedMercuriusEngine(CK, Tmax=16384, kv="foveakv", mtp=False, fovea_prefill="compressed", fovea_ir="fp32", **kw)
    e.prefill(ids)
    torch.cuda.synchronize()
    d = next(d for d in e.layers if d["kind"] == "mla")
    T = len(ids) - e.kvc["window"]
    if arm == "fovea":
        got[arm] = dict(c=un4(d["f_cc"][:T]), r=un4(d["f_cr"][:T]), gc=d["f_gc"][:T].clone(), gr=d["f_gr"][:T].clone(),
                        Mc=d["f_Mc"][:T // 128].clone(), Mr=d["f_Mr"][:T // 128].clone())
    else:
        # Compute mode can keep refinement on the host. Join planes on the coarse tensor's device.
        c2 = d["g_c2"][:T].to(d["g_cc"].device)
        r2 = d["g_r2"][:T].to(d["g_rc"].device)
        got[arm] = dict(c=(un2(d["g_cc"][:T]) << 2) | un2(c2), r=(un2(d["g_rc"][:T]) << 2) | un2(r2),
                        p3=(int(un2(d["g_c3"][:T]).max()) + int(un2(d["g_r3"][:T]).max())) if d["g_c3"].numel() else 0,
                        p3_bytes=d["g_c3"].numel() + d["g_r3"].numel(),
                        gc=d["f_gc"][:T].clone(), gr=d["f_gr"][:T].clone(),
                        Mc=d["f_Mc"][:T // 128].clone(), Mr=d["f_Mr"][:T // 128].clone(), code=e.fovea["code"])
    del e, d
    gc.collect(); torch.cuda.empty_cache()
f, g = got["fovea"], got["glance"]
r = {"N": len(ids), "tokens_compared": int(f["c"].shape[0]), "code": g["code"],
     "latent_idx_equal": float((f["c"] == g["c"]).float().mean()), "rope_idx_equal": float((f["r"] == g["r"]).float().mean()),
     "third_plane_max": g["p3"], "third_plane_bytes": g["p3_bytes"], "gains_equal": bool(torch.equal(f["gc"], g["gc"]) and torch.equal(f["gr"], g["gr"])),
     "means_equal": bool(torch.equal(f["Mc"], g["Mc"]) and torch.equal(f["Mr"], g["Mr"]))}
print(json.dumps(r))
ok = r["latent_idx_equal"] > 0.99999 and r["rope_idx_equal"] > 0.99999 and r["third_plane_max"] == 0 and r["gains_equal"]
print("PASS" if ok else "FAIL")
sys.exit(0 if ok else 1)
