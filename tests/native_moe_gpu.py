"""Synthetic G=8 native MoE read gate. Requires a prebuilt SparsePage extension."""
import importlib.util
import os
from pathlib import Path

from hgrt import cuda_sched


def main():
    if cuda_sched.apply() != "blocking":
        raise RuntimeError("use blocking CUDA scheduling")
    import torch
    from sparsepage.ext import _EXT
    from hgrt.moe import engine as moe, kvstore

    name = "sparsepage_kernels_d256"
    so = Path(os.environ["SPARSEPAGE_BUILD_DIR"]) / name / (name + ".so")
    spec = importlib.util.spec_from_file_location(name, so)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    _EXT[256] = mod  # no JIT
    torch.manual_seed(12)
    k, v = torch.randn(2, 2, 1152, 256, device="cuda", dtype=torch.bfloat16)
    if cuda_sched.current() != ("blocking", True):
        raise RuntimeError(f"unexpected CUDA sync mode {cuda_sched.current()}")
    q = torch.randn(16, 256, device="cuda")
    out = torch.empty(16 * 256, device="cuda")
    worst = 0.0
    for policy in ("legacy", "shared_v1"):
        r = moe.MoeRunner.__new__(moe.MoeRunner)
        r.mc = moe.MoeConfig(foveakv=False, sparsepage=True, native_policy=policy, exact_read=128, cluster_win=1024)
        r.attn_ids, r.Hkv, r.hd, r.G = [0], 2, 256, 8
        r._alloc_kv(1280)
        c = r.stores[0]
        assert c.cache.use_kernel
        c.observe_q(torch.randn(16, 1023, 256, device="cuda"), 0)
        c.put(k[:, :1023], v[:, :1023])
        c.end_prefill()
        saved = kvstore.state(c)
        dense = moe.Dense16(c, c.n, 8)
        for _ in range(2):
            for p in (1023, 1024, 1025):
                r._attend_qkv(0, dense, q, k[:, p][None], v[:, p][None], out)
                ref = c.cache.attend_ref(q)
                torch.testing.assert_close(out.view_as(q), ref, atol=2e-4, rtol=1e-3)
                worst = max(worst, (out.view_as(q) - ref).abs().max().item())
                m = c.cache.n_open()
                assert torch.equal(c.cache.sel[:, :m].sort().values, c.cache.last_sel.sort().values)
            kvstore.load(c, saved)
            dense.n = c.n
    print(f"RESULT native_moe G=8 D=256 clustered policies=2 reads=12 max_abs={worst:.8g} sync=blocking")


if __name__ == "__main__":
    main()
