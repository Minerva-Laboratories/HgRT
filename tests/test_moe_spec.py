"""spec.gdn_rows (B rows at once, every row's state kept) == the module's one-token path row after row (CPU)."""
import torch

from hgrt.generic.adapters import LinCache


def test_gdn_rows_matches_steps(monkeypatch):
    import transformers.models.qwen3_5_moe.modeling_qwen3_5_moe as M
    for n in ("torch_recurrent_gated_delta_rule", "causal_conv1d_update", "torch_chunk_gated_delta_rule"):
        # Newer Transformers wrappers dispatch CPU inputs to their torch fallback.
        fn = getattr(M, n)
        monkeypatch.setattr(M, n, getattr(fn, "__wrapped__", fn))
    from transformers import Qwen3_5MoeTextConfig
    from transformers.models.qwen3_5_moe.modeling_qwen3_5_moe import Qwen3_5MoeGatedDeltaNet
    from hgrt.moe.spec import gdn_rows
    torch.manual_seed(0)
    cfg = Qwen3_5MoeTextConfig(hidden_size=64, linear_num_value_heads=4, linear_num_key_heads=2, linear_key_head_dim=16,
                               linear_value_head_dim=16, linear_conv_kernel_dim=4, num_hidden_layers=1,
                               layer_types=["linear_attention"])
    m = Qwen3_5MoeGatedDeltaNet(cfg, 0).float().eval()
    B, H = 4, 64
    x = torch.randn(1, B, H)
    c = LinCache([0])
    with torch.no_grad():
        c.layers[0].conv_states[0] = torch.randn(1, m.conv_dim, 4)  # some history
        c.layers[0].recurrent_states[0] = 0.1 * torch.randn(1, 4, 16, 16)
        conv0 = c.layers[0].conv_states[0].clone()
        rec0 = c.layers[0].recurrent_states[0].clone()
        conv_out = torch.zeros(B, *conv0.shape)
        rec_out = torch.zeros(B, *rec0.shape)
        y = gdn_rows(m, x, conv0.clone(), rec0.clone(), conv_out, rec_out)
        for j in range(B):
            yj = m(x[:, j:j + 1], cache_params=c)
            assert torch.allclose(yj[0, 0], y[0, j], atol=1e-5), j
            assert torch.allclose(c.layers[0].conv_states[0], conv_out[j], atol=1e-6), j
            assert torch.allclose(c.layers[0].recurrent_states[0].float(), rec_out[j], atol=1e-5), j


def test_shared_verifier_row_views(monkeypatch):
    """one Verifier for every row count: rows(B) gives B-row views of the Bmax buffers (same storage), per-B union
    counters, and the Speculator hands out that one object (CPU; pinned memory and the device patched to the CPU)"""
    import types
    from hgrt.generic.adapters import LinCache
    from hgrt.moe import spec
    monkeypatch.setattr(spec, "DEV", "cpu")
    z0 = torch.zeros
    monkeypatch.setattr(spec.torch, "zeros", lambda *s, pin_memory=False, **kw: z0(*s, **kw))
    lin = LinCache([0])
    lin.layers[0].conv_states[0] = torch.zeros(1, 8, 4)
    lin.layers[0].recurrent_states[0] = torch.zeros(1, 2, 4, 4)
    R = types.SimpleNamespace(H=16, hd=8, stream_dtype=torch.float32, topk=4, attn_ids=[1], Hkv=2, G=2, lin=lin)
    v = spec.Verifier(R, 5)
    assert v.B == 5
    for B in (2, 5, 1, 3):
        v.rows(B)
        assert v.b["h"].shape == (1, B, 16) and v.b["q"][1].shape == (1, 4, B, 8) and v.b["gate"][1].shape == (1, B, 32)
        assert v.b["q"][1].data_ptr() == v.full["q"][1].data_ptr() and v.rec_out[0].shape[0] == B
        assert v.np["hids"].shape == (B, 4)
        v.full["hx"].zero_()
        v.np["hx"][:] = B                                          # numpy view writes the shared buffer's first B rows
        assert float(v.full["hx"][:B].min()) == B and float(v.full["hx"][B:].abs().sum()) == 0
        v.ustat["events"] += B
    assert {B: u["events"] for B, u in v.ustats.items()} == {5: 5, 2: 2, 1: 1, 3: 3}
    v.reset_ustats()
    assert all(u["events"] == 0 for u in v.ustats.values())
    S = spec.Speculator.__new__(spec.Speculator)
    S.R, S.k, S.shared, S.ver = R, 4, None, None
    a, b = S._verifier(2), S._verifier(5)
    assert a is b and S.shared.B == 5 and set(S.vers) == {5, 2}
    try:
        S._verifier(6)
        raise AssertionError("6 rows > k + 1 accepted")
    except AssertionError as e:
        assert "accepted" not in str(e)


def test_auto_prefix_selection():
    """select="prefix": stops drafting when no longer prefix can win, verifies the best expected-rate prefix"""
    import types
    import numpy as np
    from hgrt.moe import spec
    from hgrt.spec_policy import DepthPolicy

    class Head:
        n = 0

        def forward(self, h, toks, pos, main_hidden=True):
            lg = np.zeros((1, 8), np.float32)
            lg[0, 3] = 10.0                                   # top-1 probability ~1
            return lg, np.zeros((1, 4), np.float32)

    for V, want in (({1: 0.1, 2: 0.2, 3: 0.21, 4: 0.22, 5: 0.23}, 4),     # flat after 2 rows: all 4 drafts
                    ({1: 0.1, 2: 1.0, 3: 2.0, 4: 3.0, 5: 4.0}, 0)):       # rows very expensive: no draft
        S = spec.Speculator.__new__(spec.Speculator)
        S.k, S.auto, S.select, S.head = 4, True, "prefix", Head()
        S.vt, S.stats = dict(V), dict(draft_s=0.0, passes=0)
        S.head_skip, S.plain0, S.probe, S._hq, S._v1_at = False, True, 64, [], 0
        S.pol = DepthPolicy(4, S._vcost)
        S.pol.begin(100)
        S.pol.dstep = 0.001
        d = S._draft(np.zeros((1, 4), np.float32), [1], np.asarray([99]))
        assert len(d) == want, (V, d)


def test_auto_pricing_prior_probe_and_head_skip():
    """V(1) prior scaled down from the fewest rows measured; plain probe when V(1) is unmeasured; head skipped
    (rows queued) when the 0-draft pass wins under the mean acceptance, caught up in one batched head pass after"""
    import numpy as np
    import torch
    from hgrt.moe import spec
    from hgrt.spec_policy import DepthPolicy

    class Head:
        n = 0
        calls = []

        def forward(self, h, toks, pos, main_hidden=True):
            self.calls.append(len(toks))
            lg = np.zeros((1, 8), np.float32)
            lg[0, 3] = 10.0
            return lg, np.zeros((1, 4), np.float32)

    def mk(V, passes):
        S = spec.Speculator.__new__(spec.Speculator)
        S.k, S.auto, S.select, S.head = 4, True, "prefix", Head()
        S.vt, S.stats = dict(V), dict(draft_s=0.0, passes=passes)
        S.head_skip, S.head_look, S.skipped = False, 16, 0
        S.plain0, S.probe, S._hq, S._v1_at = True, 64, [], 0
        S.pol = DepthPolicy(4, S._vcost)
        S.pol.begin(100)
        S.pol.dstep = 0.001
        return S

    S = mk({2: 0.26}, 0)
    assert abs(S._vcost(1, 0) - 0.2) < 1e-9 and abs(S._vcost(3, 0) - 0.32) < 1e-9
    S = mk({2: 0.2, 3: 0.21, 4: 0.22, 5: 0.23}, 8)          # drafting wins, but V(1) unmeasured after 8 passes
    assert S._draft(np.zeros((1, 4), np.float32), [1], np.asarray([99])) == []
    S = mk({1: 0.1, 2: 0.2, 3: 0.21, 4: 0.22, 5: 0.23}, 8)  # measured now: drafts
    assert len(S._draft(np.zeros((1, 4), np.float32), [1], np.asarray([99]))) == 4
    S = mk({1: 0.1, 2: 1.0, 3: 2.0, 4: 3.0, 5: 4.0}, 9)     # plain wins: head skipped, rows queued
    S.head_skip = True
    S.head.calls = []
    assert S._draft(torch.zeros(1, 4), [1], np.asarray([99])) == [] and S.head.calls == []
    assert S._draft(torch.zeros(1, 4), [2], np.asarray([100])) == [] and S.skipped == 2
    S.stats["passes"] = 16                                  # a look pass: one batched catch-up of all 3 rows
    S._draft(torch.zeros(1, 4), [3], np.asarray([101]))
    assert S.head.calls[0] == 3 and S._hq == []
