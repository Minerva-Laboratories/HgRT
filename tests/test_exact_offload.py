"""kv "exact" with exact_offload (exact cache in pinned host memory, segment-major prefill, eager decode) and Glance
alone (kv "exact" + glance: Glance page selection over the exact cache, kept pages read exactly).

Engine checks need CUDA and HGRT_MERCURIUS05 (a mercurius-packed-v1 dir)."""
import gc
import math
import os

import pytest
import torch

cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
ckpt = pytest.mark.skipif(not os.environ.get("HGRT_MERCURIUS05"), reason="set HGRT_MERCURIUS05 to a mercurius-packed-v1 dir")


def _ids(n, seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.randint(1000, 60000, (n,), generator=g).tolist()


def _free():
    gc.collect()
    torch.cuda.empty_cache()


def _decode(e, n):
    """greedy, eager (_rows without graphs): n tokens after the prompt -> (tokens, logits of each step (n, V) fp32)"""
    toks, lg = [int(e.pick[0])], [e.logits[0].clone()]
    for _ in range(n - 1):
        e.toks[:1].fill_(toks[-1])
        e.posM[:1].copy_(e.pos)
        e._rows(1, False)
        e.pos.add_(1)
        toks.append(int(e.pick[0]))
        lg.append(e.logits[0].clone())
    return toks, torch.stack(lg)


@cuda
@ckpt
@pytest.mark.parametrize("x_attn", ["eff", "mla"])
def test_exact_offload_matches_gpu_exact(x_attn, monkeypatch):
    """the host-resident exact cache (segment-major prefill, sliced attention) gives the logits of the GPU exact cache
    (chunk-major prefill, one SDPA per chunk; decode kernel mla_lat_attn) to bf16 attention rounding, and the same
    greedy tokens."""
    from hgrt import mercurius_packed as mp
    monkeypatch.setattr(mp, "X_SLICE", 1024)               # several slices (and merges) at this length
    monkeypatch.setattr(mp, "X_ATTN", x_attn)               # the prefill attention (eff: per-group keys; mla: shared)
    ids = _ids(2900)
    e = mp.PackedMercuriusEngine(os.environ["HGRT_MERCURIUS05"], Tmax=4096, maxM=1, kv="exact", mtp=False)
    e.reset()
    e.prefill(ids, chunk=1024)
    ta, la = _decode(e, 12)
    del e
    _free()
    e = mp.PackedMercuriusEngine(os.environ["HGRT_MERCURIUS05"], Tmax=4096, maxM=1, kv="exact", mtp=False,
                                 exact_offload=True)
    assert e.layers[3]["xh"].is_pinned()
    e.reset()
    e.prefill(ids, chunk=1024)
    tb, lb = _decode(e, 12)
    del e
    _free()
    d = (la - lb).abs()
    print("max |dlogit|", float(d.max()), "mean", float(d.mean()))
    assert ta == tb
    assert float(d.mean()) < 2e-2 and float(d.max()) < 0.5


@cuda
@ckpt
def test_glance_alone_keep_all_is_exact_and_shared_prefill(monkeypatch):
    """Glance alone with keep = 1 reads every token: the exact read's tokens and logits bit for bit; snapshot / restore gives the exact read bit for bit again; keep = 0.2 reads the
    expected pages (ceil(0.2 npg) incl. page 0, + the partial region)."""
    from hgrt import mercurius_packed as mp
    monkeypatch.setattr(mp, "X_SLICE", 1024)
    ids = _ids(3300, seed=1)
    e = mp.PackedMercuriusEngine(os.environ["HGRT_MERCURIUS05"], Tmax=4096, maxM=1, kv="exact", mtp=False,
                                 exact_offload=True, glance={"keep": 1.0, "summary_bits": 4})
    e.reset()
    e.prefill(ids, chunk=1024)
    mla = [d for d in e.layers if d["kind"] == "mla"]
    assert int(mla[0]["g_nsum"]) == (3300 + 1 - 128) // 128
    assert not torch.equal(mla[0]["g_tmap"][128:7 * 128].cpu(), torch.arange(128, 7 * 128, dtype=torch.int32))  # clustered
    assert torch.equal(mla[0]["g_tmap"][7 * 128:].cpu(), torch.arange(7 * 128, mla[0]["g_tmap"].numel(), dtype=torch.int32))
    snap = e.x_snapshot()
    e.set_glance_exact(False)
    tx, lx = _decode(e, 300)                              # crosses page boundaries (summaries in the Glance runs)
    e.x_restore(snap)
    tx2, lx2 = _decode(e, 300)
    assert tx == tx2 and torch.equal(lx, lx2)
    e.x_restore(snap)
    e.set_glance_exact(True)
    tg, lg = _decode(e, 300)
    assert e.x_kept == 3300 + 299                         # keep = 1: every token
    d = (lx - lg).abs()
    print("keep=1 vs exact: max |dlogit|", float(d.max()), "mean", float(d.mean()))
    assert tx == tg and torch.equal(lx, lg)              # same keys in the same order: bit for bit
    e.x_restore(snap)
    e._glance_x["keep"] = 0.2
    tg2, _ = _decode(e, 4)
    t = 3300 + 2                                          # the last row fed
    npg = (t + 1 - 128) // 128
    assert e.x_kept == math.ceil(0.2 * npg) * 128 + (t + 1 - npg * 128)
    del e
    _free()


@cuda
@ckpt
def test_glance_select_equals_glance_attn_selection():
    """glance_select (selection only) returns the page lists of glance_attn's own selection on the same queries,
    summaries, ring and 1 / rms (Glance + FoveaKV engine, compute mode, s4 summaries, decode across page boundaries)."""
    from hgrt import glance_mla as gm
    from hgrt.mercurius_packed import PackedMercuriusEngine
    e = PackedMercuriusEngine(os.environ["HGRT_MERCURIUS05"], Tmax=4096, maxM=1, glance={"summary_bits": 4},
                              fovea_prefill="exact", mtp=False)
    ids = _ids(3000, seed=2)
    e.reset()
    e.prefill(ids)
    e.calibrate_fovea()
    gx, NP = gm.gext(), e.g_NP
    z = lambda *s, dt=torch.float32: torch.zeros(*s, dtype=dt, device="cuda")
    S = dict(est=z(16 * NP), blse=z(16), psc=z(NP), cnt=z(1, dt=torch.int32), pl=z(NP, dt=torch.int32),
             n=z(1, dt=torch.int32), ns=z(1, dt=torch.int32))
    orig, res = e._glance_decode, []

    def dec(d, M, ql, qlr, olat):
        orig(d, M, ql, qlr, olat)
        sel = [d["g_mu"], d["g_U"], d["g_lr"], S["est"], S["blse"], S["psc"], d["g_p0c"], d["g_p0r"], S["cnt"], d["g_sq"],
               d["g_ss"]]
        gx.glance_select([e.b_qr[:M], ql], e.posM, M, e.nsf, sel, [d["f_ring_c"], d["f_ring_r"], d["f_ir"], S["pl"], S["n"],
                         S["ns"]], [NP, -1], [d["D"] ** -0.5, e.glance["summary_sigma"], e.glance["keep"]])
        n = int(e.g_npsel[0])
        res.append((n, int(S["n"][0]), torch.equal(e.g_plist[:n], S["pl"][:n]), int(e.g_nslot[0]) == int(S["ns"][0])))
    e._glance_decode = dec
    tok = int(e.pick[0])
    for _ in range(260):
        e.step(tok)
        tok = int(e.pick[0])
    assert len(res) == 260 * 8 and all(a == b and same and ns for a, b, same, ns in res)
    assert min(r[0] for r in res) >= 2
    e = None                     # (not del: e is referenced in a nested scope; Cython-compiled tests)
    _free()
