"""Verifier segments that retain the exact single-row arithmetic of MoeRunner."""

from copy import copy

import numpy as np
import torch


class OrderedRows:
    """Capture each row once per attention path and hand all rows to the experts together.

    A row uses the runner's ordinary segments, including its actual recurrent
    module. The segments refer to that row's own fixed buffers. Only KV writes
    reach the runner during verification. The caller commits the recurrent
    state of the accepted row after verification.
    """

    def __init__(self, verifier):
        v = verifier
        R = v.R
        self.captured = {}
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

    def _row(self, v, ga, j):
        # All addresses are tied to row j in the maximum-size allocation.
        # The count of rows in a verification call never changes them.
        runner = self.rows[j]
        previous = self.rows[j - 1].lin if j else v.R.lin
        result = []
        for fn, att, moe in runner._segments(ga):
            def run(fn=fn, moe=moe, att=att):
                if moe in previous.layers:
                    dst, src = runner.lin.layers[moe], previous.layers[moe]
                    dst.conv_states[0].copy_(src.conv_states[0])
                    dst.recurrent_states[0].copy_(src.recurrent_states[0])
                fn()
                if att is None and moe is None:
                    v.full["hraw"][j].copy_(runner.b["h"][0, 0].float(), non_blocking=True)
            result.append((run, att, moe))
        return result

    @staticmethod
    def _together(plans):
        result = []
        for group in zip(*plans, strict=True):
            _, att, moe = group[0]
            assert all((a, m) == (att, moe) for _, a, m in group)

            def run(group=group):
                for fn, _, _ in group:
                    fn()
            result.append((run, att, moe))
        return result

    def segments(self, v, ga):
        return self._together([self._row(v, ga, j) for j in range(v.B)])

    def capture(self, v, ga):
        # Avoid retaining 1+2+...+B copies of every captured segment. One
        # ordered segment touches only its private linear buffers. Warm-up
        # can therefore read the previous row without saving the live state.
        plans = self.captured.setdefault(ga, [])
        while len(plans) < v.B:
            row = self._row(v, ga, len(plans))
            plans.append(v._capture_segments(row, save_live=False))
        return self._together(plans[:v.B])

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
