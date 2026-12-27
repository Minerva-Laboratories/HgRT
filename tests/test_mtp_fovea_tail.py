"""The MTP head's FoveaKV cache (mtp_kv="foveakv") host bookkeeping under the default codec: appends in pieces, a state
save / restore and a draft rewrite keep the exact rows (first block and recent window) equal to what was written. CPU:
append and encode are plain tensor ops; attend (CUDA kernels) is not run here."""
import pytest
import torch

from hgrt import deps
from hgrt import mercurius_packed as mp

pytestmark = pytest.mark.skipif(deps.foveakv_gpu().CODEC != "v2", reason="codec v2 (the default)")


def _check(c, k, v):
    w0 = max(0, c.n - 128)
    keep = list(range(min(128, w0))) + list(range(w0, c.n))
    kt, vt = c.tail()
    assert torch.equal(kt, k[keep].to(torch.bfloat16)) and torch.equal(vt, v[keep].to(torch.bfloat16))


def test_mtp_fovea_append_state_restore(monkeypatch):
    monkeypatch.setattr(mp, "DEV", "cpu")
    torch.manual_seed(0)
    c = mp._mtp_fovea(4, deps.foveakv_gpu().D, 4096, dict(offload=False))
    k, v = torch.randn(2, 1200, 4, deps.foveakv_gpu().D)
    mp._fkv_append(c, k[:300], v[:300])
    _check(c, k, v)
    s = mp.mtp_fovea_state(c)
    mp._fkv_append(c, k[300:1000], v[300:1000])
    _check(c, k, v)
    mp.mtp_fovea_restore(c, s)
    _check(c, k, v)
    mp._fkv_append(c, k[300:700], v[300:700])
    mp._fkv_truncate(c, 690)                       # drafts past position 690 are rewritten
    mp._fkv_append(c, k[690:1200], v[690:1200])
    assert c.n == 1200
    _check(c, k, v)
