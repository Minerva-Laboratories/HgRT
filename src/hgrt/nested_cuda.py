"""CUDA entry points for nested precision, shared by standalone and paged decode."""
import ctypes as ct
from functools import lru_cache
import os
from pathlib import Path

import torch


class Stage(ct.Structure):
    _fields_ = [(s, ct.c_void_p) for s in
                "plane ids order live gain mean grid lut q prefix level logits rows selected_gain selected_mean".split()] + [
                    (s, ct.c_int) for s in "n slots capacity width index stride group staged compact page_stride start".split()]


@lru_cache(None)
def extension():
    from .ext_load import load
    dst = Path(os.environ.get("HGRT_BUILD_DIR", "~/.cache/hgrt")).expanduser() / "nested"
    dst.mkdir(parents=True, exist_ok=True)
    if (dst / "lock").exists():
        raise RuntimeError(f"nested build lock in {dst}")
    path = load("hgrt_nested", [str(Path(__file__).parent / "csrc/nested.cu")],
                build_directory=str(dst), is_python_module=False,
                extra_cuda_cflags=["-O3", "-allow-unsupported-compiler"])
    lib = ct.CDLL(path)
    fn = lib.nested_launch_v4
    fn.argtypes = [ct.POINTER(Stage), ct.c_int, ct.c_int, ct.c_int, ct.c_void_p, ct.c_void_p, ct.c_void_p]
    fn.restype = ct.c_int
    fn.archive = lib.nested_archive
    fn.archive.argtypes = [ct.POINTER(Archive), ct.c_void_p, ct.c_int, ct.c_void_p]
    fn.archive.restype = ct.c_int
    return fn


def pointer(t):
    if t is None:
        return None
    if not t.is_contiguous() or not (t.is_cuda or t.is_pinned()):
        raise ValueError("nested CUDA pass needs contiguous GPU or mapped host storage")
    return t.data_ptr()


def decode(c, qr, ids, exact_lse, live=None, length=None, window=None, *, slots=None, start=0):
    """Keep addresses, lengths, and ranking on device across graph replays."""
    from .stack import BLK, D, G
    fn = extension()
    h, device = c.Hkv, qr.device
    page_stride = 0
    if ids is not None and (ids.ndim != 2 or ids.size(0) != h or ids.device != device):
        raise ValueError("invalid nested CUDA index table")
    if slots is None:
        slots = ids.size(1)
    elif ids is not None:
        if slots % BLK or slots > ids.size(1)*BLK:
            raise ValueError("invalid selected page extent")
        page_stride = ids.size(1)
    elif start < 0 or start % BLK or start + slots > c.cap:
        raise ValueError("invalid standalone span")
    if D not in (128, 256) or qr.shape != (c.Hkv, G, D) or not 0 < slots <= c.cap:
        raise ValueError("invalid nested CUDA geometry")
    if qr.dtype != torch.float32 or (ids is not None and ids.dtype != torch.int32) or (live is not None and live.dtype != torch.int32):
        raise TypeError("nested CUDA expects fp32 queries and int32 indices")
    stream = torch.cuda.current_stream(device).cuda_stream
    logits = qr.new_full((h, G, slots), -torch.inf)
    prefix = torch.empty((h, slots, D), dtype=torch.uint8, device=device)
    level = torch.empty((h, slots), device=device, dtype=torch.uint8)
    p = Stage(page_stride=page_stride, start=start, ids=pointer(ids), q=pointer(qr), prefix=pointer(prefix), level=pointer(level),
              logits=pointer(logits), slots=slots, capacity=c.cap, stride=c.glut_stride, group=G)

    def launch(op, weights=None, out=None):
        status = fn(ct.byref(p), h, D, op, pointer(weights), pointer(out), stream)
        if status:
            raise RuntimeError(f"nested CUDA pass {op} returned {status}")

    # A padded graph may have more slots than live tokens. The metadata
    # kernel checks the device count before dereferencing any page ID.
    compact = (window is None or page_stride != 0) and not c.kg8.is_cuda and slots % BLK == 0
    if compact:
        gains = torch.empty((h, slots), device=device, dtype=torch.int16)
        means = torch.empty((h, slots//128, D), device=device, dtype=torch.float16)
        p.selected_gain, p.selected_mean = pointer(gains), pointer(means)
        p.compact = 1

    def promote(name, i, active, count):
        plane = c.planes[name+str(i)]
        p.staged = c.plan.placement[i] == "nvme"
        if p.staged:
            # Sparse file access is host I/O. Transfer only requested packed rows.
            if page_stride or ids is None:
                raise ValueError("file staging needs explicit token indices")
            selected = ids if active is None else ids.gather(1, active.long())
            plane = plane[torch.arange(h)[:, None], selected.cpu().long()].to(device)
        p.plane, p.width, p.index = pointer(plane), c.plan.bits[i], i
        p.order, p.live = pointer(active), pointer(count)
        p.n = slots if active is None else active.size(1)
        p.gain, p.mean = pointer(getattr(c, name+"g8")), pointer(getattr(c, name+"mu"))
        if compact:
            if i == 0:
                launch(3)
            p.gain, p.mean = p.selected_gain, p.selected_mean
        p.grid, p.lut = pointer(c.glut[name]), pointer(c.level_luts[name+str(i)])
        launch(int(name == "v"))

    if window is not None:
        # Fixed extents let the CUDA GEMMs and the softmax follow the exact
        # reference layout. K/V share the same transient row workspace.
        if live is not None:
            raise ValueError("fixed-size CUDA reduction requires concrete lengths")
        exact, v = window
        rows = qr.new_empty((h, slots, D))
        p.rows = pointer(rows)
    active, count = None, live
    stages = []
    for i, size in enumerate(c.plan.counts(slots, c.cap if live is not None else c.n)):
        if not size:
            break
        if i:
            if window is not None:
                scores = torch.cat((logits, exact), -1).log_softmax(-1)[..., :slots].amax(1)
            else:
                lse = torch.logaddexp(exact_lse, logits.logsumexp(-1))
                scores = qr.new_empty((h, slots))
                launch(4, lse.contiguous(), scores)
            if active is not None:
                scores = scores.gather(1, active.long())
                if count is not None:
                    scores.masked_fill_(torch.arange(active.size(1), device=device) >= count, -torch.inf)
            order = scores.topk(size, sorted=live is not None or window is not None).indices
            active = order.int() if active is None else active.gather(1, order)
            if live is not None:
                budget = (length.double() * c.plan.fractions[i-1]).ceil().int()
                count = torch.minimum(live, budget).contiguous()
        promote("k", i, active, count)
        if window is not None:
            keys = rows.view(-1)[:h*size*D].view(h,size,D)
            updated = qr @ keys.transpose(1, 2)
            if active is None:
                logits = updated
            else:
                logits.scatter_(2, active.long()[:, None].expand(-1,G,-1), updated)
        stages.append((active, count))

    for i, (active, count) in enumerate(stages):
        promote("v", i, active, count)
    if window is not None:
        weights, tail = torch.cat((logits, exact), -1).softmax(-1).split((slots, exact.size(-1)), -1)
        return ((weights @ rows) @ c.R + tail @ v.transpose(0,1).float()).flatten(0,1)
    p.lut, p.live = pointer(c.value_luts), pointer(live)
    weights = logits.softmax(-1)
    partial = qr.new_empty(((slots+127)//128, h, G, D))
    launch(2, weights, partial)
    return logits.logsumexp(-1), partial.sum(0)


def fixed_pages(c, qs, qr, pages):
    from .stack import BLK
    k, v = c._exact()
    exact = qs @ k.float().permute(1, 2, 0)
    if "nvme" in c.plan.placement:
        ids = (pages[..., None] * BLK + torch.arange(BLK, device=qr.device, dtype=torch.int32)).flatten(1)
        return decode(c, qr, ids.int(), None, window=(exact, v))
    # Preserve live GEMM dimensions while addressing the selector directly.
    return decode(c, qr, pages.int().contiguous(), None, window=(exact, v),
                  slots=pages.size(1) * BLK)


def pages(c, qr, selected, slots, exact_lse, live, length):
    lse, acc = decode(c, qr, selected, exact_lse, live, length, slots=slots)
    return lse[None], torch.ones_like(lse)[None], acc[None]


def standalone(c, q, length=None):
    from .stack import BLK, G, D, fg
    qs = (q.float()*c.scale).view(c.Hkv, G, D)
    live = None
    if length is None:
        start, end = c.comp_range()
        k, v = c.tail()
    else:
        start, end = BLK, c.cap - fg.W
        live = (length - fg.W - BLK).int()
        idx = torch.arange(fg.W, device=q.device) + length - fg.W - c.ncomp_dev
        k = torch.cat((c.kfirst, c.kraw.index_select(0, idx)))
        v = torch.cat((c.vfirst, c.vraw.index_select(0, idx)))
    exact = qs @ k.float().permute(1, 2, 0)
    if end <= start:
        return (exact.softmax(-1) @ v.transpose(0, 1).float()).flatten(0, 1)
    if length is None:
        qr = (qs @ c.Rt).contiguous()
        if "nvme" in c.plan.placement:
            ids = torch.arange(start, end, device=q.device, dtype=torch.int32).expand(c.Hkv, -1).contiguous()
            return decode(c, qr, ids, None, window=(exact, v))
        return decode(c, qr, None, None, window=(exact, v), slots=end-start, start=start)
    out = exact.softmax(-1) @ v.transpose(0, 1).float()
    base = exact.logsumexp(-1)
    lse, acc = decode(c, (qs @ c.Rt).contiguous(), None, base, live, length, slots=end-start, start=start)
    total = torch.logaddexp(lse, base)
    out = out * (base-total).exp()[..., None] + (acc @ c.R) * (lse-total).exp()[..., None]
    return out.flatten(0, 1)


class Archive(ct.Structure):
    _fields_ = [("plane", ct.c_void_p*8), ("bits", ct.c_int*8), ("staged", ct.c_int*8)] + [
        (s, ct.c_int) for s in "levels capacity heads start head0 rows dim stride".split()] + [
        (s, ct.c_void_p) for s in "gain mean grid lut ids".split()]


def archive(c, name, start, rows, *, codes=None, head=None, ids=None):
    """CUDA pack or full-precision prefill gather, with file staging only for file levels."""
    from .stack import D
    write = codes is not None
    head0 = 0 if head is None else head
    heads = c.Hkv if head is None else 1
    if head0 < 0 or head0 >= c.Hkv or start < 0 or start+rows > c.cap:
        raise ValueError("invalid archive span")
    if ids is not None:
        ids = ids.to(device=c.dev, dtype=torch.int32).contiguous()
    if write:
        buf = codes.to(torch.uint8).contiguous()
        if buf.shape != (rows, heads, D):
            raise ValueError("invalid shape for nested pack")
    else:
        buf = torch.empty((heads, rows, D), device=c.dev, dtype=torch.float32)
    if not rows:
        return buf
    desc = Archive(levels=len(c.plan.bits), capacity=c.cap, heads=heads, start=start, head0=head0,
                   rows=rows, dim=D, stride=c.glut_stride, gain=pointer(getattr(c,name+"g8")),
                   mean=pointer(getattr(c,name+"mu")), grid=pointer(c.glut[name]),
                   lut=pointer(c.level_luts[name+str(len(c.plan.bits)-1)]), ids=pointer(ids))
    staged = {}
    for i, width in enumerate(c.plan.bits):
        plane = c.planes[name+str(i)]
        if c.plan.placement[i] == "nvme":
            desc.staged[i] = 1
            if write:
                plane = torch.empty((heads, rows, width, D//8), device=c.dev, dtype=torch.uint8)
            else:
                span = slice(start, start+rows) if ids is None else ids.cpu().long()
                plane = plane[head0:head0+heads, span].to(c.dev).contiguous()
            staged[i] = plane
        desc.bits[i], desc.plane[i] = width, pointer(plane)
    fn = extension().archive
    status = fn(ct.byref(desc), pointer(buf), int(write), torch.cuda.current_stream(c.dev).cuda_stream)
    if status:
        raise RuntimeError(f"nested CUDA archive returned {status}")
    if write:
        for i, data in staged.items():
            c.planes[name+str(i)][:, start:start+rows].copy_(data)
        return
    return buf if head is None else buf[0]
