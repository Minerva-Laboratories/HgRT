"""Verifier segments that retain the exact single-row arithmetic of MoeRunner."""

from copy import copy

import numpy as np
import torch


class OrderedRows:
    """Run one graph per layer over B rows, with one host expert handoff.

    A row uses the runner's ordinary segments, including its actual recurrent
    module. The segments refer to that row's own fixed buffers. Only KV writes
    reach the runner during verification. The caller commits the recurrent
    state of the accepted row after verification.
    """

    def __init__(self, verifier):
        v = verifier
        R = v.R
        self.rows = []
        for j in range(v.Bmax):
            row = copy(R)
            row.lin = type(R.lin)(list(R.lin.layers))
            row.lin.static = True
            for i, state in row.lin.layers.items():
                state.conv_states[0] = v.co_full[i][j]
                state.recurrent_states[0] = v.ro_full[i][j]
            row.b = self._buffers(v, j)
            self.rows.append(row)

    @staticmethod
    def _buffers(v, j):
        b = {}
        for name, template in v.R.b.items():
            if name in ("cos", "sin", "hnext"):
                b[name] = torch.empty_like(template, pin_memory=template.is_pinned())
            elif name in v.full:
                dim = v.ROWDIM[name]
                if isinstance(template, dict):
                    b[name] = {i: t.narrow(dim, j, 1) for i, t in v.full[name].items()}
                else:
                    b[name] = v.full[name].narrow(dim, j, 1).view_as(template)
        return b

    def segments(self, v, ga):
        runners = self.rows[:v.B]
        plans = [r._segments(ga) for r in runners]
        result = []
        for group in zip(*plans, strict=True):
            _, att, moe = group[0]

            def run(group=group, moe=moe, att=att):
                previous = v.R.lin
                for j, ((fn, _, _), r) in enumerate(zip(group, runners, strict=True)):
                    if moe in previous.layers:
                        dst, src = r.lin.layers[moe], previous.layers[moe]
                        dst.conv_states[0].copy_(src.conv_states[0])
                        dst.recurrent_states[0].copy_(src.recurrent_states[0])
                    fn()
                    if att is None and moe is None:
                        v.full["hraw"][j].copy_(r.b["h"][0, 0].float(), non_blocking=True)
                    previous = r.lin
            result.append((run, att, moe))
        return result

    def prefetch(self, B, i):
        r = self.rows[0]
        jobs = []
        for d in range(r.mc.prefetch_depth if r.mc.prefetch else 0):
            if i + d + 1 >= r.n_layers:
                break
            predicted = [x.b["hnext"][d].numpy()[:r.mc.prefetch] for x in self.rows[:B]]
            ids = list(dict.fromkeys(int(e) for row in zip(*predicted) for e in row))
            jobs.append((i + d + 1, ids, 2 * r.mc.prefetch))
        return jobs

    @staticmethod
    def logits(R, hidden):
        # Return owned storage just as the ordinary verifier does.
        result = np.empty((len(hidden), R.lm.rows), np.float32)
        for j in range(len(hidden)):
            R.lm(hidden[j:j+1], out=result[j:j+1])
        return result
