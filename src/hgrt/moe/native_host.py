"""Native memory snapshots retain live KV and summaries, omitting transient staging data."""

import torch

from .native import PAGE


def _contract(c):
    s = c.cache
    return (s.Tmax, s.Hkv, s.D, c.group, s.window, s.exact_read, s.rho, s.heads, s.summary_bits,
            s.cluster_win, s.seed_policy, s.stable_pages, s.budget_rule)


def _views(c, n, npg):
    """Store retired rows once even while the short exact reader still holds a device copy."""
    s, h = c.cache, c.host
    split = npg * PAGE
    start = 0 if n <= h.limit else split
    tensors = dict(k=s.k[:, :split], v=s.v[:, :split],
                   tail_k=h.tail_k[:, split - start:n - start],
                   tail_v=h.tail_v[:, split - start:n - start])
    names = ("sq", "ss") if s.summary_bits == 4 else ("mu", "U")
    for name in names + ("lamres",):
        tensors[name] = getattr(s, name)[:, :npg]
    return tensors, start


def dump_host(c):
    """Copy a stable snapshot after the stream's last device-to-host retirement."""
    s, h = c.cache, c.host
    if h.pin:
        torch.cuda.current_stream(h.device).synchronize()
    views, start = _views(c, c.n, s.npg)
    if start != h.start:
        raise ValueError("native host tail does not match the current page count")
    return {"contract": _contract(c), "payload": {k: v.to("cpu", copy=True) for k, v in views.items()}}


def restore_host(c, snap, state, segments, pinned):
    s, h = c.cache, c.host
    if snap.get("contract") != _contract(c):
        raise ValueError("incompatible native memory configuration")
    n, cut, npg, start, qq, nq = state
    if (not all(type(i) is int and i >= 0 for i in (n, cut, npg, start, nq, pinned))
            or not pinned <= n == cut <= s.Tmax or npg != max(0, (n - s.window) // PAGE)
            or start > s.cap or (qq is None) != (nq == 0)):
        raise ValueError("incompatible native memory state")
    if qq is not None and (qq.shape != (s.Hkv, s.D, s.D) or qq.dtype != torch.float32):
        raise ValueError("incompatible native query statistics")
    end = PAGE
    for a, b in segments:
        if not end <= a < b <= npg * PAGE or a % PAGE or b % PAGE:
            raise ValueError("incompatible native clustered segments")
        end = b
    views, offset = _views(c, n, npg)
    saved = snap["payload"]
    if set(saved) != set(views) or any(
            not isinstance(saved[k], torch.Tensor) or saved[k].device.type != "cpu"
            or saved[k].shape != v.shape or saved[k].dtype != v.dtype for k, v in views.items()):
        raise ValueError("incompatible native memory tensors")
    # CPU overwrites of a pinned archive must wait for preceding writes and gathers.
    if h.pin:
        torch.cuda.current_stream(h.device).synchronize()
    c._clear_replicas()
    for k, v in views.items():
        v.copy_(saved[k])
    for archive, sink, tail in ((s.k, h.sink_k, h.tail_k), (s.v, h.sink_v, h.tail_v)):
        if npg:
            sink.copy_(archive[:, :PAGE])
            if not offset:
                tail[:, :npg * PAGE].copy_(archive[:, :npg * PAGE])
    h.start = offset
    c.segments, c.pinned = list(segments), pinned
    s.qm = None
    c.restore(state)
