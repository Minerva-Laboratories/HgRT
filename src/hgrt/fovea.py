"""FoveaKV without page filtering. Use the codec's own exact window."""
import torch

from . import refinement
from .stack import BLK, D, G, fg


class NestedFovea(refinement.LevelDiagnostics, fg.GainShape):
    def __init__(self, heads, cap, device, plan, directory):
        host = torch.device(device).type == "cuda" and plan.placement[0] != "gpu"
        super().__init__(heads, cap, device, residual=True, offload=host, host_archive=host,
                         code_writer=refinement.encode)
        self.plan = plan
        self.custom_levels = True
        refinement.allocate(self, D, directory)

    def attend(self, q):
        start, end = self.comp_range()
        with torch.autocast(device_type=q.device.type, enabled=False):
            ids = torch.arange(start, end, device=q.device).expand(self.Hkv, -1)
            return refinement.attend_ids(self, q, ids, self.tail())

    def read_bits(self):
        start, end = self.comp_range()
        count = end - start
        sizes = self.plan.counts(count, self.n)
        codes = sum(b * n for b, n in zip(self.plan.bits, sizes))
        metadata = count * (self.gain_bits / D + 16 / BLK)
        return (codes + metadata + 16 * (self.n - count)) / self.n


def standalone(policy, heads, cap, device, head_dim, group_size):
    policy.validate(sparsepage=False)
    if head_dim not in (None, D) or group_size not in (None, G):
        raise ValueError(f"FoveaKV loaded for D={D}, G={G}, requested D={head_dim}, G={group_size}")
    plan = policy.refinement()
    if plan.uses_codec_passes and torch.device(device).type == "cuda":
        c = fg.FoveaKV(heads, cap, device, k_frac=plan.fractions[0],
                        offload=plan.placement[-1] == "host", host_archive=policy.kv_mem)
    else:
        c = NestedFovea(heads, cap, device, plan, policy.tier_dir)
    c.plan, c.plan_key = plan, repr(plan)
    c.name = f"FoveaKV {plan}"
    return c
