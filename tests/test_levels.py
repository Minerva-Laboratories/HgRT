"""Exercise the shared plan from both public interfaces."""
import pytest
import torch

from hgrt import kvstore, refinement
from hgrt.caches import PagePolicy, make_cache
from hgrt.moe.engine import MoeConfig
from hgrt.stack import D, G


def test_default():
    for mem in (False, True):
        c = make_cache("glance20" + ("-mem" if mem else ""), 1, 2048, "cpu")
        cfg = MoeConfig(kv_mem=mem, foveakv=True, sparsepage=True)
        assert c.plan == PagePolicy.from_config(cfg).refinement()
        assert c.plan.bits == (2, 2) and c.plan.fractions == (.05,)
        assert c.plan.placement == (("host", "host") if mem else ("gpu", "host"))
        assert c.plan.uses_codec_passes
    assert make_cache("glance20-whole", 1, 2048, "cpu").plan is None


@pytest.mark.parametrize("options", [
    dict(levels=9), dict(level_bits=(2, 7)), dict(precision=4, level_bits=(2, 3)), dict(precision=1), dict(level_bits=(0, 4)), dict(levels=3, level_bits=(2, 2)),
    dict(levels=3, refine_fractions=(.1,)), dict(levels=3, refine_fractions=(.1, .2)),
    dict(level_placement=("host", "host")), dict(kv_mem=True, level_placement=("host", "gpu")),
    dict(level_placement=("gpu", "disk")), dict(whole_pages=True, levels=2)
])
def test_invalid(options):
    with pytest.raises(ValueError):
        PagePolicy(**options).validate()


def exercise(device, directory, incremental):
    torch.manual_seed(412)
    n, h = 1536, 2
    k, v = torch.randn(2, n, h, D, device=device, dtype=torch.bfloat16)
    q = torch.randn(h * G, D, device=device)

    def build(policy):
        c = policy.build(h, n + 512, D, G, device, incremental=incremental)
        if incremental:
            kvstore.append_rows(c, k.transpose(0, 1), v.transpose(0, 1))
            c.end_prefill()
        else:
            c.prefill(k.float(), v.float())
            c.after_prefill()
        return c

    baseline = build(PagePolicy(cluster_win=0))
    for bits, fractions, placement in [
        ((2, 1, 1), (.05, .05), ("gpu", "host", "nvme")),
        ((1, 1, 1, 1), (1., 1., 1.), ("host", "host", "nvme", "nvme")),
        ((1, 3), (1.,), ("gpu", "gpu")),
        ((3, 1), (1.,), ("host", "nvme")),
        ((2, 1, 1), (0., 0.), ("host", "host", "host"))
    ]:
        cfg = MoeConfig(foveakv=True, sparsepage=True, cluster_win=0, level_bits=bits,
                        refine_fractions=fractions, level_placement=placement,
                        kv_mem=placement[0] != "gpu", tier_dir=str(directory))
        policy = PagePolicy.from_config(cfg)
        c = build(policy)
        assert c.graph_ready() == ("nvme" not in placement)
        assert not hasattr(c, "khi")
        assert sum(x.numel() for x in c.planes.values()) == h*c.cap*D
        if device == "cuda":
            for i, place in enumerate(placement):
                assert c.planes["k"+str(i)].is_cuda == (place == "gpu")
            assert c.kmu.is_cuda == (not cfg.kv_mem)
        for s in "kv":
            expected = kvstore.decode(baseline, s, 128, 512)
            assert torch.equal(expected, kvstore.decode(c, s, 128, 512))
            ids = torch.tensor([301, 128, 509], device=device)
            assert torch.equal(expected[1, ids-128], kvstore.decode_tok(c, s, 1, ids))
        restored = c.dequant()
        for x, y in zip(restored, baseline.dequant()):
            torch.testing.assert_close(x[128:c.raw0], y[128:c.raw0])
        baseline.fine_fraction = fractions[-1]
        actual = c.attend(q)
        expected = baseline.attend_ref(q)
        torch.testing.assert_close(actual, expected, atol=2e-4, rtol=2e-3)
        state = kvstore.dump(c)
        c.planes["v0"].zero_()
        kvstore.restore(c, state)
        assert torch.equal(actual, c.attend(q))
        with pytest.raises(ValueError):
            kvstore.restore(baseline, state)


@pytest.mark.parametrize("incremental", [False, True])
def test_nested(tmp_path, incremental):
    exercise("cpu", tmp_path, incremental)


@pytest.mark.gpu
def test_nested_gpu(tmp_path):
    for incremental in (False, True):
        exercise("cuda", tmp_path, incremental)


def test_nested_reads(monkeypatch):
    cfg = MoeConfig(sparsepage=True, foveakv=True, levels=3, refine_fractions=(.1, .025),
                    cluster_win=0, level_placement=("gpu", "host", "host"))
    c = make_cache(cfg.kv_read(), 1, 2048, "cpu")
    assert c.plan == PagePolicy.from_config(cfg).refinement()
    c.prefill(*torch.randn(2, 1536, 1, D))
    c.after_prefill()
    original = refinement.fetch
    calls = []

    def track(cache, name, i, heads, ids, prefix):
        calls.append((name, i, set(ids.flatten().tolist())))
        return original(cache, name, i, heads, ids, prefix)

    monkeypatch.setattr(refinement, "fetch", track)
    c.attend(torch.randn(G, D))
    assert [(s, i, len(ids)) for s, i, ids in calls] == [
        (s, i, n) for s in "kv" for i, n in enumerate((c.n_open()*128, 154, 39))]
    assert calls[2][2] < calls[1][2] < calls[0][2]
    assert [x[2] for x in calls[:3]] == [x[2] for x in calls[3:]]
    assert min(calls[0][2]) >= 128 and max(calls[0][2]) < c._raw0()


def standalone_check(device, directory):
    from hgrt.fovea import standalone
    torch.manual_seed(710)
    k, v = torch.randn(2, 1543, 2, D, device=device, dtype=torch.bfloat16)
    q = torch.randn(2 * G, D, device=device)
    for mem in (False, True):
        cfg = MoeConfig(sparsepage=False, foveakv=True, kv_mem=mem)
        cfg.validate_read()
        a = make_cache(cfg.kv_read(), 2, 2048, device)
        cfg.level_bits, cfg.refine_fractions = (2, 1, 1), (.05, .05)
        cfg.level_placement = ("host" if mem else "gpu", "host", "nvme")
        cfg.tier_dir = str(directory)
        b = standalone(PagePolicy.from_config(cfg), 2, 2048, device, D, G)
        for c in (a, b):
            c.prefill(k.float(), v.float())
        assert b.read_bits() == pytest.approx(a.read_bits())
        torch.testing.assert_close(a.attend(q), b.attend(q), atol=2e-4, rtol=2e-3)
        b.append(k[:1].float(), v[:1].float())
        a.append(k[:1].float(), v[:1].float())
        torch.testing.assert_close(a.attend(q), b.attend(q), atol=2e-4, rtol=2e-3)


def test_standalone(tmp_path):
    standalone_check("cpu", tmp_path)


@pytest.mark.gpu
def test_standalone_gpu(tmp_path):
    standalone_check("cuda", tmp_path)


def precision_check(device):
    """Compare packed prefixes against quantization of the uncompressed inputs."""
    from hgrt.stack import fg
    import math
    torch.manual_seed(431)
    k, v = torch.randn(2, 1152, 1, D, device=device, dtype=torch.bfloat16)
    q = torch.randn(G, D, device=device)
    for widths in [(1, 1), (1, 2), (1, 2, 1), (2, 3), (2, 2, 2), (4, 2), (3, 2, 2), (4, 4), (1,) * 8]:
        total = sum(widths)
        policy = PagePolicy(precision=total, level_bits=widths, cluster_win=0, kv_mem=True,
                            refine_fractions=(1.,) * (len(widths)-1))
        c = policy.build(1, 1280, D, G, device)
        c.prefill(k.float(), v.float())
        c.after_prefill()
        assert c.bits == total
        assert sum(x.numel() for x in c.planes.values()) == 2*c.cap*D*total//8
        cb = fg.NestedCodebook(total, widths[0])
        bounds = torch.tensor(cb.bnd16, dtype=torch.float32, device=device)
        ids = torch.arange(128, c.raw0, device=device)[None]
        heads = torch.zeros((1, 1), dtype=torch.long, device=device)
        for name, raw in zip("kv", (k, v)):
            x = raw[128:c.raw0, 0].float().view(-1, 128, D)
            mean = x.mean(1, keepdim=True).half().float()
            y = ((x - mean) @ c.Rt).reshape(1, -1, D)
            index = torch.bucketize(y / y.norm(dim=-1, keepdim=True) * math.sqrt(D), bounds)
            prefix = None
            for i in range(len(widths)):
                prefix = refinement.fetch(c, name, i, heads, ids, prefix)
                assert torch.equal(prefix.long(), index >> (total - sum(widths[:i+1])))
            gain = c.glut[name][getattr(c, name+"g8")[0, 128:c.raw0].long().to(device)]
            centers = torch.tensor(cb.lut16, dtype=torch.float32, device=device)
            centers *= (1 - cb.mse_fine)**(-.5 if name == "k" else -1)
            expected = centers[index] * gain[:, None] + (mean @ c.Rt).half().float().repeat_interleave(128, 0).view(1,-1,D)
            torch.testing.assert_close(kvstore.decode(c, name, 128, c.raw0), expected, rtol=1e-5, atol=1e-5)
        actual = c.attend(q)
        tok = ((c.last_sel[0, :, None]-1)*128 + torch.arange(128, device=device)).flatten()
        keys, values = [kvstore.decode(c, s, 128, c.raw0)[0, tok] @ c.R for s in "kv"]
        kt, vt = c._exact()
        logits = (q * c.scale) @ torch.cat([keys, kt[:, 0].float()]).T
        want = logits.softmax(-1) @ torch.cat([values, vt[:, 0].float()])
        torch.testing.assert_close(actual, want, atol=2e-4, rtol=2e-3)


def test_precision():
    precision_check("cpu")
    assert PagePolicy(levels=3).refinement().bits == (2, 2, 2)
    assert PagePolicy(precision=7, levels=3).refinement().bits == (3, 2, 2)
    assert make_cache("glance20-precision6-levels3", 1, 2048, "cpu").plan.bits == (2, 2, 2)


@pytest.mark.gpu
def test_precision_gpu():
    precision_check("cuda")


def mixed_check(device):
    """Independent 2+2+2 selection and direct mixed softmax for unequal budgets."""
    from hgrt.stack import fg
    torch.manual_seed(513)
    n = 2048
    c = make_cache("glance20-levels3-refine10,3-mem-c0", 1, n+128, device)
    k, v = torch.randn(2, n, 1, D, device=device, dtype=torch.bfloat16)
    q = torch.randn(G, D, device=device)
    c.prefill(k.float(), v.float())
    c.after_prefill()
    got = c.attend(q)
    ids = (c.last_sel[0, :, None]*128 + torch.arange(128, device=device)).flatten()
    kt, vt = c._exact()
    query = q*c.scale
    active = torch.arange(ids.numel(), device=device)
    raw = {}
    for name, x in zip("kv", (k, v)):
        blocks = x.float().view(-1, 128, D)
        y = ((blocks - blocks.mean(1, keepdim=True).half().float()) @ c.Rt).view(-1, D)[ids]
        raw[name] = y / y.norm(dim=-1, keepdim=True) * D**.5
    mixed = {}
    for precision, count in [(2, ids.numel()), (4, 205), (6, 62)]:
        if precision > 2:
            scores = logits.log_softmax(-1)[:, active].amax(0)
            active = active[scores.topk(count).indices]
        cb = fg.NestedCodebook(6, precision)
        centers = torch.tensor(cb.lut4, device=device, dtype=torch.float32)
        edges = torch.tensor(cb.bnd4, device=device, dtype=torch.float32)
        for name in "kv":
            idx = torch.bucketize(raw[name][active], edges)
            gains = c.glut[name][getattr(c, name+"g8")[0].to(device).long()[ids[active]]]
            means = getattr(c, name+"mu")[0].to(device)[ids[active]//128].float()
            scale = (1 - cb.mse_coarse)**(-.5 if name == "k" else -1)
            if precision == 2:
                mixed[name] = torch.empty_like(raw[name])
            mixed[name][active] = ((centers[idx]*scale)*gains[:, None] + means) @ c.R
        logits = query @ torch.cat([mixed["k"], kt[:, 0].float()]).T
    want = logits.softmax(-1) @ torch.cat([mixed["v"], vt[:, 0].float()])
    torch.testing.assert_close(got, want, atol=2e-4, rtol=2e-3)


def test_mixed():
    mixed_check("cpu")


@pytest.mark.gpu
def test_mixed_gpu():
    mixed_check("cuda")


def test_cli(monkeypatch):
    from hgrt.serve import moe

    class Configured(Exception):
        pass

    def capture(model, name, ctx, config, *args, **kwargs):
        config.validate_read()
        assert config.precision == 6
        plan = PagePolicy.from_config(config).refinement()
        assert plan.bits == (2, 2, 2) and plan.fractions == (.10, .03)
        assert plan.placement == ("host", "host", "nvme")
        raise Configured

    monkeypatch.setattr(moe, "MoeBackend", capture)
    with pytest.raises(Configured):
        moe.main("--model dummy --kv-bits 6 --levels 3 --level-bits 2,2,2 --kv-mem "
                 "--level-placement host,host,nvme --refine-fractions .10,.03".split())
