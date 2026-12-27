"""Key naming and the int8 round-to-nearest rule of the W8A16 checkpoints (FoveaKV paper tools/w8_quantize.py)."""
import re

import torch

SKIP = re.compile(r"^(model\.visual\.|visual\.|mtp\.|model\.mtp)")
LAYER_W = re.compile(r"^model\.layers\.\d+\..+\.weight$")


def map_key(k):
    return k.replace("model.language_model.", "model.")


def quantize(t):
    """2-D weight -> (int8 q, bf16 per-row scale): s = absmax / 127 (bf16), q = round(w / s) clamped to [-127, 127]."""
    w = t.float()
    sc = (w.abs().amax(1) / 127).clamp_min(1e-12).to(torch.bfloat16)
    q = torch.round(w / sc.float()[:, None]).clamp(-127, 127).to(torch.int8)
    return q.contiguous(), sc.contiguous()


def is_layer_weight(mk, t):
    return bool(LAYER_W.match(mk)) and t.dim() == 2
