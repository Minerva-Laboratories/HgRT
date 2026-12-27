"""Trace-driven simulation of the expert tiers (no weights, no timing): hit rates and NVMe bytes per token.

trace["ids"]: (layers, sequences, tokens, k) routed experts; trace["pred"][name]: (layers, sequences,
tokens, n) predicted experts of that layer from the given prediction point (layer 0 has none).
Sequences are independent sessions: every one starts cold, and `warmup` tokens are not counted."""
import numpy as np

from .policy import Slots


def simulate(ids, expert_mb, vram_slots, host_slots, vram_policy="static", host_policy="heat",
             pred=None, prefetch=0, warmup=64, wasted="host", rows=1, host_decay=0.99):
    """wasted: a prefetched read no token used "host" = enters the host pool (as a demand read does), "drop" = freed
    (the runtime before feat/moe-opt: Tiers._sweep frees it).  host_slots / vram_slots: an int or one per layer.
    rows: tokens verified together (speculative verification: B consecutive tokens' experts as one union per layer;
    an expert counts once per pass).  Also returned: PCIe MB per token of VRAM admissions (policies other than
    static / hot upload every expert they admit)."""
    L, S, T, k = ids.shape
    hs_l = list(host_slots) if np.ndim(host_slots) else [host_slots] * L
    vs_l = list(vram_slots) if np.ndim(vram_slots) else [vram_slots] * L
    n_up = n_tok = 0
    n_vram = n_host = n_miss = n_total = 0
    mb_demand = mb_wasted = 0.0
    covered = 0
    for s in range(S):
        # "hot": the VRAM set is the most routed experts of the warmup tokens (chosen online), then fixed
        vram = [Slots(vs_l[l], "static" if vram_policy == "hot" else vram_policy) for l in range(L)]
        seen = [dict() for _ in range(L)]
        host = [Slots(hs_l[l], host_policy, decay=host_decay if host_policy == "lfuh" else 0.98) for l in range(L)]
        for t in range(0, T - rows + 1, rows):
            count = t >= warmup
            n_tok += rows if count else 0
            if vram_policy == "hot" and warmup <= t < warmup + rows:
                for l in range(L):
                    vram[l] = Slots(vs_l[l], "static")
                    for e in sorted(seen[l], key=seen[l].get, reverse=True)[:vs_l[l]]:
                        vram[l].insert(e)
                        host[l].uses.pop(e, None)
            for l in range(L):
                need = list(dict.fromkeys(int(e) for e in ids[l, s, t:t + rows].reshape(-1)))
                need_set = set(need)
                if t < warmup:
                    for e in need:
                        seen[l][e] = seen[l].get(e, 0) + 1
                v, h = vram[l], host[l]
                v.tick(), h.tick()
                fetched = set()
                if pred is not None and prefetch and l > 0:
                    fetched = {int(e) for e in pred[l, s, t:t + rows, :prefetch].reshape(-1) if e not in v and e not in h}
                    if count:
                        mb_wasted += len(fetched - need_set) * expert_mb
                for e in need:
                    tier = 0 if e in v else 1 if e in h else 2
                    if count:
                        n_total += 1
                        n_vram += tier == 0
                        n_host += tier == 1
                        if tier == 2:
                            n_miss += 1
                            mb_demand += expert_mb
                            covered += e in fetched
                for e in need:
                    if e in v:
                        v.touch(e)
                    elif v.insert(e, need_set)[0]:
                        n_up += count and vram_policy not in ("static", "hot")
                        continue
                    elif e in h:
                        h.touch(e)
                    else:
                        h.insert(e, need_set)
                if wasted == "host":
                    for e in fetched - need_set:                # a wasted read still lands in the host pool
                        h.insert(e, need_set)
    tok = n_tok
    return dict(vram_hit=n_vram / n_total, host_hit=n_host / n_total, nvme_miss=n_miss / n_total,
                nvme_demand_mb_tok=mb_demand / tok, nvme_wasted_mb_tok=mb_wasted / tok,
                prefetch_covers=covered / max(1, n_miss),
                gpu_miss_experts_tok=(n_total - n_vram) / tok, pcie_upload_mb_tok=n_up * expert_mb / tok,
                uses_tok=n_total / tok)
