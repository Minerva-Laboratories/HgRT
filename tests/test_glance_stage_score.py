"""Synthetic one-layer page stage and eager/graph tests for the packed reader."""
import pytest
import torch

from hgrt import glance_mla as gm

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA reader")


def setup_layer(r=512, n=16383, keep=.2, bits=4, m=1, code="cb4", capacity=None, splits=60):
    torch.manual_seed(314)
    dev = torch.device("cuda")
    bf, i = torch.bfloat16, torch.int32
    h, g, page = 16, 8, 128
    np = (n + m + page - 1) // page
    T = np * page
    a = r + 64
    rb = gm.rec_bytes(r)
    cap = np if capacity is None else capacity
    fill, rw = 384, 512
    def z(*shape, dt=torch.float32):
        return torch.zeros(*shape, dtype=dt, device=dev)

    def rand(*shape, dtype=torch.float32):
        return torch.randn(*shape, dtype=torch.float32, device=dev).mul_(.1).to(dtype)

    def host(*shape):
        return torch.randint(256, shape, dtype=torch.uint8, pin_memory=True)

    raw = host(np, rb)
    gains = raw[:, page * (r//4 + 16):].view(torch.int16)
    gains.random_(450, 545)
    tmap = torch.arange(T, dtype=i, device=dev)
    pages = max(0, (n + 1 - page) // page)
    if pages > 1:
        tmap[page:pages*page] = torch.randperm((pages-1)*page, dtype=i, device=dev) + page
    pos = torch.arange(n, n+m, dtype=torch.int64, device=dev)
    q = [rand(m, h, d) for d in [64, r, 64, r]] + [gm.device_luts(dev, code)[1]]
    mu, U, sq, ss = z(0), z(0), z(0), z(0)
    if bits == 4:
        sq = torch.randint(256, (g, np, 9, a//2), device=dev, dtype=torch.uint8)
        ss = z(g, np, 9, dt=torch.float16).fill_(.02)
    else:
        mu, U = rand(g, np, a), rand(g, np, 8, a)
    sel = [mu, U, rand(g, np, 9).abs(), z(m*h*np), z(m*h), z(m*np),
           rand(page, r, dtype=bf), rand(page, 64, dtype=bf), z(m+1, dt=i),
           z(m*h), z(m*h*T), z(m*splits*h), z(m*splits*h), z(m*splits*h*r), z(m*splits*h*r),
           torch.eye(128, device=dev), z(m*h*r), sq, ss,
           z(0, dt=i), z(0, dt=i), z(np, dt=i), z(1, dt=i), z(0), z(2*np, dt=i), z(1, dt=i), raw]
    u = torch.uint8
    t = [host(fill, r//4), host(T, r//4), host(T, r//4), host(fill, 16), host(T, 16), host(T, 16),
         torch.full((fill, r//128), 512, dtype=torch.int16, pin_memory=True),
         torch.full((fill,), 512, dtype=torch.int16, pin_memory=True),
         gm.gain_table(128, dev=dev), gm.gain_table(64, dev=dev),
         rand(np, r, dtype=torch.float16), rand(np, 64, dtype=torch.float16),
         z(0, r, dt=bf), z(0, 64, dt=bf), rand(rw, r, dtype=bf), rand(rw, 64, dtype=bf),
         z(T, g).fill_(1.), tmap, z(m*np, dt=i), z(m, dt=i), z(m, dt=i),
         z(m*h*np), z(m*T), z(m*4), z(cap, rb, dt=u), z(np, dt=i), z(0), z(4, dt=torch.long)]
    factors = [v for pair in gm.shrinkage(True, code) for v in pair]
    gx = gm.gext()
    sizes = [0, 1, np, np, fill, 1]
    policy = [1/128**.5, 1., keep, .1, .05 if code == "cb6" else 0., T]
    def read(pipe):
        gx.glance_attn(q, pos, m, splits, sel, t, sizes + ([-1, 0, 1] if pipe else []), factors, policy)
    return read, q, sel, t


def assert_match(read, q, sel, t, graph=False, overflow=False):
    def scan(pipe):
        # Poison prior contents, including the slot map, to catch incomplete stores.
        t[24].fill_(37 if pipe else 93)
        t[25].fill_(-1)
        t[27].zero_()
        sel[8].zero_()
        for v in (sel[10], sel[16], t[22], t[23]):
            v.zero_()
        read(pipe)
        torch.cuda.synchronize()
        assert torch.isfinite(sel[16]).all()
        np = t[25].numel()
        m = t[19].numel()
        keep = [t[18].view(m, np)[j, :t[19][j].item()].cpu() for j in range(m)]
        pages = torch.cat(keep).unique(sorted=True)
        stage = min(len(t[24]), len(pages))
        expected = sel[26][pages[:stage].long()]
        assert torch.equal(expected, t[24][:stage].cpu())
        assert torch.equal(t[25][pages.long().to(t[25].device)].cpu()[:stage],
                           torch.arange(stage, dtype=torch.int32))
        assert t[27][0].item() == expected.numel()
        assert t[27][3].item() == len(pages) - stage
        assert overflow == (stage < len(pages))
        assert sel[8][-1].item() == 0
        return [v.detach().clone().view(torch.uint8) for v in
                (sel[8], sel[9], sel[10], sel[16], t[18], t[19], t[20], t[22], t[23], t[27])]

    for k in range(2):
        if k:
            q[0].neg_()
            q[1].neg_()
        old, new = scan(False), scan(True)
        assert all(torch.equal(a, b) for a, b in zip(old, new))
    if graph:
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            read(True)
        t[24].zero_()
        t[25].fill_(-1)
        t[27].zero_()
        sel[16].zero_()
        graph.replay()
        torch.cuda.synchronize()
        assert torch.equal(sel[16].view(torch.uint8), old[3])
        assert torch.equal(t[27].view(torch.uint8), old[-1])
    return t[27].cpu().tolist()


@pytest.mark.parametrize("r", [384, 512, 640])
@pytest.mark.parametrize("code", ["cb4", "cb6"])
@pytest.mark.parametrize("bits", [4, 32])
def test_stage_exact(r, code, bits):
    coarse, fine, writes, fails = assert_match(*setup_layer(r, bits=bits, code=code), graph=True)
    assert coarse > 0 and fine > 0 and writes == fails == 0


@pytest.mark.parametrize("n", [0, 19, 127, 128, 254, 255, 256, 509, 511, 513, 4095, 8421])
@pytest.mark.parametrize("keep", [.2, 1.])
def test_stage_boundary(n, keep):
    assert_match(*setup_layer(n=n, keep=keep, splits=7))


def test_stage_uses_shared_union_for_multiple_rows():
    assert_match(*setup_layer(m=3))


def test_stage_exhaustion_counts_every_miss():
    assert_match(*setup_layer(capacity=1), overflow=True)


def test_stage_bad_record_rejected_before_selection():
    read, _, sel, t = setup_layer()
    sel[26] = sel[26][:, 1:]
    t[19].fill_(-5)
    with pytest.raises(RuntimeError, match="invalid staged record"):
        read(True)
    assert t[19].item() == -5
