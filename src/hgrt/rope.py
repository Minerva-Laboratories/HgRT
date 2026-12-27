"""RoPE frequency tables shared by the engines. yarn_inv_freq is the YaRN rule the Mercurius engine has used since
0.3.0 (HF _compute_yarn_parameters over the rotary_dim frequencies), moved here unchanged so the teacher prefill
(hgrt.teacher) reads the same table."""
import math

import torch


def yarn_inv_freq(rs, base, dim, n0, device):
    """rs {"type": "yarn", "factor": s > 1, ["original_max_position_embeddings": n0, "beta_fast": 32, "beta_slow": 1]}
    -> (rs completed with the defaults and "attention_factor" = 0.1 ln s + 1, inv_freq (dim / 2,) fp32)."""
    rs = dict(rs)
    if rs.get("type") != "yarn" or not rs.get("factor", 0) > 1:
        raise ValueError(f"rope_scaling: {{'type': 'yarn', 'factor': > 1, ...}}, got {rs!r}")
    s, base = float(rs["factor"]), float(base)
    n0 = int(rs.setdefault("original_max_position_embeddings", n0))
    bf, bs = float(rs.setdefault("beta_fast", 32)), float(rs.setdefault("beta_slow", 1))
    corr = lambda nrot: dim * math.log(n0 / (nrot * 2 * math.pi)) / (2 * math.log(base))
    lo, hi = max(math.floor(corr(bf)), 0), min(math.ceil(corr(bs)), dim - 1)
    pf = base ** (torch.arange(0, dim, 2, dtype=torch.int64, device=device).float() / dim)
    ramp = ((torch.arange(dim // 2, device=device, dtype=torch.float32) - lo) / max(hi - lo, 1e-3)).clamp(0, 1)
    extra = 1 - ramp                                           # 1: the original frequency (high frequencies)
    inv_freq = (1.0 / (s * pf)) * (1 - extra) + (1.0 / pf) * extra
    rs["attention_factor"] = 0.1 * math.log(s) + 1.0
    return rs, inv_freq
