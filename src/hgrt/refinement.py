"""Bit budgets and storage for nested FoveaKV codebooks."""
from dataclasses import dataclass
from functools import lru_cache
import math
import os
import tempfile


@dataclass(frozen=True)
class Plan:
    bits: tuple
    fractions: tuple
    placement: tuple

    @property
    def precision(self):
        return sum(self.bits)

    @property
    def uses_codec_passes(self):
        return self.bits == (2, 2) and "nvme" not in self.placement

    def counts(self, selected, length):
        return (selected,) + tuple(min(selected, math.ceil(f * length)) for f in self.fractions)


def resolve(mem=False, tier="", fine_fraction=None, level_bits=None, refine_fractions=None,
            level_placement=None, levels=None, whole_pages=False, precision=None):
    if tier not in ("", "nvme"):
        raise ValueError("unknown storage tier")
    if whole_pages:
        if any(x is not None for x in (precision, levels, level_bits, refine_fractions, level_placement, fine_fraction)):
            raise ValueError("whole_pages conflicts with progressive settings")
        return None
    # The current packed reader accumulates one uint8 index per coordinate.
    if precision is not None and (type(precision) is not int or not 2 <= precision <= 8):
        raise ValueError("the uint8 reader supports 2 to 8 total bits")
    if levels is not None and (type(levels) is not int or not 2 <= levels <= 8):
        raise ValueError("the uint8 reader supports 2 to 8 nonempty levels")
    if level_bits is None:
        levels = levels or 2
        total = precision or min(2 * levels, 8)
        width, extra = divmod(total, levels)
        bits = tuple(width + (i < extra) for i in range(levels))
    else:
        bits = tuple(level_bits)
    if (len(bits) < 2 or (levels and levels != len(bits)) or
            any(type(x) is not int or x < 1 for x in bits) or sum(bits) > 8 or
            (precision is not None and sum(bits) != precision)):
        raise ValueError("level_bits must split the requested precision across nonempty levels (8 bits maximum)")
    if fine_fraction is not None and (len(bits) != 2 or refine_fractions is not None):
        raise ValueError("fine_fraction is shorthand for one refinement budget")
    fractions = tuple(refine_fractions) if refine_fractions is not None else (
        (fine_fraction,) if fine_fraction is not None else tuple(i / 20 for i in reversed(range(1, len(bits)))))
    if (len(fractions) != len(bits) - 1 or any(type(f) not in (float, int) or not 0 <= f <= 1 for f in fractions)
            or any(x < y for x, y in zip(fractions, fractions[1:]))):
        raise ValueError("fine_fraction or refine_fractions must give nonincreasing context fractions in [0,1]")
    if tier and level_placement is not None:
        raise ValueError("choose level_placement or kv_tier")
    places = tuple(level_placement) if level_placement is not None else (
        (tier or "host",) * len(bits) if mem else ("gpu",) + ("host",) * (len(bits) - 1))
    if len(places) != len(bits) or any(p not in ("gpu", "host", "nvme") for p in places):
        raise ValueError("supply one gpu, host or nvme placement per level")
    if ("gpu" in places if mem else places[0] != "gpu"):
        raise ValueError("memory mode offloads every level and compute mode keeps coarse codes on GPU")
    return Plan(bits, fractions, places)


@lru_cache(maxsize=36)
def codebook(total, prefix):
    from .stack import fg
    return fg.NestedCodebook(total, prefix)


def allocate(c, dim, directory):
    import torch
    c.bits = c.plan.precision
    # Every prefix merges adjacent cells of this single finest grid.
    grid = codebook(c.bits, c.plan.bits[0])
    c.code_bounds = torch.tensor(grid.bnd16, dtype=torch.float32, device=c.dev)
    c.planes = {}
    c.level_luts = {}
    precision = 0
    for i, (bits, place) in enumerate(zip(c.plan.bits, c.plan.placement)):
        precision += bits
        cb = codebook(c.bits, precision) if precision < c.bits else grid
        levels, mse = (cb.lut4, cb.mse_coarse) if precision < c.bits else (grid.lut16, grid.mse_fine)
        centers = torch.tensor(levels, dtype=torch.float32, device=c.dev)
        for name in ("k", "v"):
            key = name + str(i)
            shape = (c.Hkv, c.cap, bits, dim // 8)
            if place == "nvme":
                with tempfile.NamedTemporaryFile(dir=directory or os.getenv("HGRT_KV_TIER_DIR")) as f:
                    size = math.prod(shape)
                    os.posix_fallocate(f.fileno(), 0, size)
                    plane = torch.from_file(f.name, shared=True, size=size, dtype=torch.uint8).view(shape)
            else:
                plane = torch.zeros(shape, dtype=torch.uint8, device=c.dev if place == "gpu" else "cpu",
                                    pin_memory=place == "host" and torch.device(c.dev).type == "cuda")
            c.planes[key] = plane
            scale = (1 - mse) ** (-.5 if name == "k" else -1) if c.shrink else 1.
            c.level_luts[key] = centers * scale
    if torch.device(c.dev).type == "cuda":
        c.value_luts = torch.zeros(len(c.plan.bits), 256, device=c.dev, dtype=torch.float32)
        for i in range(len(c.plan.bits)):
            values = c.level_luts["v"+str(i)]
            c.value_luts[i, :len(values)].copy_(values)


def encode(c, name, a, b, codes):
    import torch
    if codes.is_cuda:
        from .nested_cuda import archive
        return archive(c, name, a, b-a, codes=codes)
    shifts = torch.arange(8, device=codes.device, dtype=torch.uint8)
    x = codes.to(torch.uint8).transpose(0, 1).unflatten(-1, (-1, 8))
    shift = c.plan.precision
    for i, bits in enumerate(c.plan.bits):
        dst = c.planes[name + str(i)][:, a:b]
        for j in range(bits):
            shift -= 1
            dst[:, :, j].copy_((((x >> shift) & 1) << shifts).sum(-1, dtype=torch.uint8))


def fetch(c, name, i, heads, ids, prefix=None):
    import torch
    plane = c.planes[name + str(i)]
    data = plane[heads.to(plane.device), ids.to(plane.device)].to(c.dev)
    shifts = torch.arange(8, device=c.dev, dtype=torch.uint8)
    result = prefix
    for byte in data.unbind(-2):
        bit = ((byte[..., None] >> shifts) & 1).flatten(-2)
        result = bit if result is None else (result << 1) | bit
    return result


def factors(c, name, heads, ids, *, aligned=False):
    from .stack import BLK
    g, mu = getattr(c, name+"g8"), getattr(c, name+"mu")
    h, t = heads.to(g.device), ids.to(g.device)
    idx = g[h, t].to(c.dev).long()
    lut = c.glut[name]
    gain = lut.view(-1, c.glut_stride)[heads, idx] if c.glut_stride else lut[idx]
    # Selected pages are complete and aligned. Transfer one block mean per page.
    if aligned:
        means = mu[h, t[:, ::BLK] // BLK].to(c.dev).repeat_interleave(BLK, 1)
    else:
        means = mu[h, t // BLK].to(c.dev)
    return gain[..., None], means


def decode(c, name, heads, ids):
    codes = None
    for i in range(len(c.plan.bits)):
        codes = fetch(c, name, i, heads, ids, codes)
    gain, mean = factors(c, name, heads, ids)
    return c.level_luts[name + str(i)][codes.long()] * gain + mean


class LevelDiagnostics:
    """Diagnostic full expansion only. Decode reads individual levels instead."""

    def dequant(self, fine_mask=None):
        import torch
        if not getattr(self, "custom_levels", False):
            return super().dequant(fine_mask)
        heads = torch.arange(self.Hkv, device=self.dev)[:, None]
        ids = torch.arange(self.n_comp, device=self.dev)[None]
        out = []
        for name in "kv":
            y = decode(self, name, heads, ids)
            if fine_mask is not None:
                idx = fetch(self, name, 0, heads, ids)
                gain, mean = factors(self, name, heads, ids)
                coarse = self.level_luts[name+"0"][idx.long()] * gain + mean
                y = torch.where(fine_mask[..., None], y, coarse)
            out.append((y @ self.R).transpose(0, 1))
        return out


def attend(c, q, pages):
    """Eager gather. Only the surviving token indices cross the next tier."""
    import torch
    from .stack import BLK
    ids = (pages[..., None].long() * BLK + torch.arange(BLK, device=q.device)).flatten(1)
    return attend_ids(c, q, ids, c._exact(), aligned=True)


def attend_ids(c, q, ids, window, *, aligned=False):
    import torch
    from .stack import D, G
    qs = (q.float() * c.scale).view(c.Hkv, G, D)
    qr = qs @ c.Rt
    k, v = window
    exact = qs @ k.float().permute(1, 2, 0)
    if ids.size(1) == 0:
        return (exact.softmax(-1) @ v.transpose(0, 1).float()).flatten(0, 1)
    heads = torch.arange(c.Hkv, device=q.device)[:, None]
    active = torch.arange(ids.size(1), device=q.device).expand_as(ids)
    counts = c.plan.counts(ids.size(1), c.n)
    gains, means = factors(c, "k", heads, ids, aligned=aligned)
    logits = qr.new_empty(c.Hkv, G, ids.size(1))
    stages = []
    prefix = None
    for i, count in enumerate(counts):
        if not count:
            break
        if i:
            mass = torch.cat((logits, exact), -1).log_softmax(-1)[..., :ids.size(1)].amax(1)
            order = mass.gather(1, active).topk(count).indices
            active = active.gather(1, order)
            prefix = prefix[heads, order]
        selected = ids.gather(1, active)
        prefix = fetch(c, "k", i, heads, selected, prefix)
        keys = c.level_luts["k" + str(i)][prefix.long()]
        keys = keys * gains[heads, active] + means[heads, active]
        # Replace only promoted logits. Retain all other tokens in the normalizer.
        logits.scatter_(2, active[:, None].expand(-1, G, -1), qr @ keys.transpose(1, 2))
        stages.append((active, selected))
        del keys

    del gains, means, prefix
    archive, tail = torch.cat((logits, exact), -1).softmax(-1).split((ids.size(1), exact.size(-1)), -1)
    gains, means = factors(c, "v", heads, ids, aligned=aligned)
    codes = None
    for i, (active, selected) in enumerate(stages):
        prefix = codes[heads, active] if i else None
        bits = fetch(c, "v", i, heads, selected, prefix)
        rows = c.level_luts["v" + str(i)][bits.long()]
        if i:
            codes[heads, active] = bits
            values[heads, active] = rows
        else:
            codes, values = bits, rows
    values.mul_(gains).add_(means)
    return ((archive @ values) @ c.R + tail @ v.transpose(0, 1).float()).flatten(0, 1)
