"""SparsePage selection followed by nested 2+2 refinement on the selected tokens."""

import math

import torch


def refine(c, qr, pages, tokens, tpb, exact_lse, live=None, length=None):
    """Run the existing codec passes directly on mapped host or resident planes.

    The first pass addresses selected pages, the second only the hot token
    indices. KV_MARK excludes hot tokens from the final coarse-value pass.
    Logits use physical addresses to match the codec ABI and live for one
    layer only. Graph bounds are static, both actual counts stay on device.
    """
    from .stack import BLK, G, fg

    if c.custom_levels:
        from .nested_cuda import pages as nested_pages
        return nested_pages(c, qr, pages, tokens, exact_lse, live, length)
    h = c.Hkv
    graph = live is not None
    nb = math.ceil(tokens / tpb)
    k = min(tokens, math.ceil(c.fine_fraction * (c.cap if graph else c.n)))
    tf = fg.FINE_TPB
    part = c._partials(nb + math.ceil(k / tf))
    coarse = c._gs_args(0, 0, c.k4, c.v4)
    args = (1, qr, h, c.cap, 0)
    if not k:
        fg.run_pass(*args, tokens, None, tpb, 0, part, pages=pages, n_dev=live, **coarse)
        return part

    logits = torch.empty(h, G, c.cap, device=c.dev, dtype=torch.float32)
    fg.run_pass(*args, tokens, None, tpb, 0, part, pages=pages, n_dev=live,
                logits=logits, kvmode=fg.KV_NO_V, **coarse)
    # Page zero and the tail contribute to normalization, never to the candidates.
    offsets = torch.arange(tokens, device=c.dev, dtype=torch.int32)
    ids = pages[:, :tokens // BLK]
    if graph:
        ids = torch.where(offsets[::BLK] < live, ids, 0)
    physical = (ids[:, :, None] * BLK + offsets[:BLK]).flatten(1)
    selected = logits.gather(2, physical.long()[:, None].expand(-1, G, -1))
    if graph:
        selected.masked_fill_((offsets >= live)[None, None], -math.inf)
    lse = torch.logaddexp(exact_lse, torch.logsumexp(selected, dim=-1))
    scores = (selected - lse[..., None]).amax(1)
    order = scores.topk(k, dim=-1, sorted=graph).indices
    hot = physical.gather(1, order).contiguous()
    count = None
    if graph:
        budget = ((length.double() * c.fine_fraction).ceil()).to(torch.int32)
        count = torch.minimum(live, budget).contiguous()
    fg.run_pass(*args, k, hot, tf, nb, part, n_dev=count, logits=logits, kvmode=fg.KV_MARK,
                **c._gs_args(1, 1, c.k16, c.v16))
    fg.run_pass(*args, tokens, None, tpb, 0, part, pages=pages, n_dev=live,
                logits=logits, kvmode=fg.KV_LOGITS_IN, **coarse)
    return part


def reference(c, q, pages):
    """Independent eager oracle. Expand all codes only in this diagnostic path."""
    from copy import copy
    from .stack import BLK, D, G

    view = copy(c)
    for plane in c.PLANES:
        setattr(view, plane, getattr(c, plane).to(q.device))
    mask = torch.zeros(c.Hkv, c.n_comp, dtype=torch.bool, device=q.device)
    keys, _ = view.dequant(mask)
    kt, vt = c._exact()
    qs = (q.float() * c.scale).view(c.Hkv, G, D)
    ids = (pages[..., None] * BLK + torch.arange(BLK, device=q.device)).flatten(1)
    k = min(ids.shape[1], math.ceil(c.fine_fraction * c.n))
    for h, tok in enumerate(ids):
        logits = qs[h] @ torch.cat([keys[tok, h], kt[:, h].float()]).T
        scores = logits.log_softmax(-1)[:, :len(tok)].amax(0)
        mask[h, tok[scores.topk(k).indices]] = True
    keys, values = view.dequant(mask)
    out = []
    for h, tok in enumerate(ids):
        logits = qs[h] @ torch.cat([keys[tok, h], kt[:, h].float()]).T
        out.append(logits.softmax(-1) @ torch.cat([values[tok, h], vt[:, h].float()]))
    return torch.cat(out)
