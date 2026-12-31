"""Snapshots of live native KV and summaries, independent of device scratch and cached replicas."""
import torch

from .native import PAGE


def _contract(c):
    s = c.cache
    return (getattr(s, "Tmax", s.cap), s.Hkv, s.D, c.group, s.window, s.exact_read, s.rho, s.heads,
            s.summary_bits, s.cluster_win, getattr(s, "seed_policy", "legacy"),
            getattr(s, "stable_pages", False), getattr(s, "budget_rule", "legacy"))


def _reader(s):
    return (s.score_kind, s.rk, s.cov, s.bound, s.sig, s.pages, getattr(s, "scale", s.D ** -0.5))


def _views(c, n, npg):
    """Keep each KV entry once, even when the short exact reader holds an extra device copy."""
    s, h = c.cache, c.host
    split = n if h is None else npg * PAGE
    tensors = dict(k=s.k[:, :split], v=s.v[:, :split])
    start = 0
    if h is not None:
        start = 0 if n <= h.limit else split
        for name in ("tail_k", "tail_v"):
            tensors[name] = getattr(h, name)[:, split - start:n - start]
    for name in ("sq", "ss", "mu", "U", "mx", "mn", "lamres"):
        t = getattr(s, name, None)
        if t is not None:
            tensors[name] = t[:, :npg]
    return tensors, start


def dump_native(c):
    """Take a snapshot after the current stream has finished writing the host archive."""
    s, h = c.cache, c.host
    if h is not None and h.pin:
        torch.cuda.current_stream(h.device).synchronize()
    views, start = _views(c, c.n, s.npg)
    if h is not None and start != h.start:
        raise ValueError("native host tail does not match the current page count")
    key = "resident" if h is None else "contract"
    return {key: _contract(c), "reader": _reader(s),
            "payload": {k: v.to("cpu", copy=True) for k, v in views.items()}}


def _validate_state(c, state, segments, pinned):
    s = c.cache
    if not isinstance(state, (list, tuple)) or len(state) != 6:
        raise ValueError("invalid native memory state")
    n, cut, npg, start, qq, nq = state
    if (not all(type(i) is int and i >= 0 for i in (n, cut, npg, start, nq, pinned))
            or not pinned <= n == cut <= getattr(s, "Tmax", s.cap) or npg != max(0, (n - s.window) // PAGE)
            or not PAGE <= start <= s.cap or start % PAGE or (qq is None) != (nq == 0)):
        raise ValueError("incompatible native memory state")
    if qq is not None and (not isinstance(qq, torch.Tensor) or qq.layout != torch.strided
                           or qq.device.type != "cpu" or qq.shape != (s.Hkv, s.D, s.D) or qq.dtype != torch.float32):
        raise ValueError("incompatible native query statistics")
    if not isinstance(segments, (list, tuple)):
        raise ValueError("invalid native clustered segments")
    end = PAGE
    for item in segments:
        if (not isinstance(item, (list, tuple)) or len(item) != 2 or any(type(k) is not int for k in item)):
            raise ValueError("invalid native clustered segments")
        a, b = item
        if not end <= a < b <= min(npg * PAGE, start) or a % PAGE or b % PAGE:
            raise ValueError("incompatible native clustered segments")
        end = b
    return n, npg


def _legacy_views(c, raw, n, npg, views):
    """Import the earlier full-capacity resident format without replacing any destination attributes."""
    s = c.cache
    fixed = ("cap", "Hkv", "D", "window", "exact_read", "heads", "summary_bits", "cluster_win",
             "score_kind", "rk", "cov", "bound", "sig", "pages")
    policy = (raw.get("seed_policy", "legacy"), raw.get("stable_pages", False), raw.get("budget_rule", "legacy"))
    if (any(raw.get(k) != getattr(s, k) for k in fixed)
            or raw.get("Tmax", raw.get("cap")) != getattr(s, "Tmax", s.cap)
            or raw.get("_rho", raw.get("rho")) != s.rho or policy != _contract(c)[-3:]
            or raw.get("scale", s.D ** -0.5) != _reader(s)[-1] or raw.get("n") != n or raw.get("npg") != npg):
        raise ValueError("incompatible native memory configuration")
    saved = {}
    for name, target in views.items():
        old = raw.get(name)
        if (not isinstance(old, torch.Tensor) or old.layout != torch.strided
                or old.shape != getattr(s, name).shape):
            raise ValueError("incompatible native memory tensors")
        saved[name] = old[:, :target.shape[1]]
    return saved


def restore_native(c, snap, state, segments, pinned):
    s, h = c.cache, c.host
    n, npg = _validate_state(c, state, segments, pinned)
    views, offset = _views(c, n, npg)
    if h is None and "resident" not in snap:
        saved = _legacy_views(c, snap, n, npg, views)
    else:
        key = "resident" if h is None else "contract"
        # Older host snapshots came only from the final native reader with its fixed constants.
        if snap.get(key) != _contract(c) or snap.get("reader", _reader(s) if h is not None else None) != _reader(s):
            raise ValueError("incompatible native memory configuration")
        saved = snap.get("payload")
    if not isinstance(saved, dict) or set(saved) != set(views) or any(
            not isinstance(saved[k], torch.Tensor) or saved[k].device.type != "cpu"
            or saved[k].layout != torch.strided or saved[k].shape != v.shape or saved[k].dtype != v.dtype
            for k, v in views.items()):
        raise ValueError("incompatible native memory tensors")
    # All checks precede mutation. Pinned storage may still be in use by an asynchronous gather.
    if h is not None and h.pin:
        torch.cuda.current_stream(h.device).synchronize()
    c._clear_replicas()
    for k, v in views.items():
        v.copy_(saved[k])
    if h is not None:
        if npg:
            for archive, sink, tail in ((s.k, h.sink_k, h.tail_k), (s.v, h.sink_v, h.tail_v)):
                sink.copy_(archive[:, :PAGE])
                if not offset:
                    tail[:, :npg * PAGE].copy_(archive[:, :npg * PAGE])
        h.start = offset
    c.segments, c.pinned = list(segments), pinned
    s.qm = s.last_sel = None
    s.cl_end = 0
    c.restore(state)
