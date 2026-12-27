"""prefill_cmp.py A.npz B.npz: max |diff| of the prefill's last logits and of the decode logits, first differing
decode token, and the reference token's logit minus the row max at that step (near 0: a near-tie)."""
import json
import sys

import numpy as np

A, B = np.load(sys.argv[1]), np.load(sys.argv[2])
ta, tb = A["toks"], B["toks"]
n = min(len(ta), len(tb))
fd = next((i for i in range(n) if ta[i] != tb[i]), None)
out = dict(last_max_abs=float(np.abs(A["last"] - B["last"]).max()), last_bit_equal=bool(np.array_equal(A["last"], B["last"])),
           decode_max_abs=float(np.abs(A["logits"][:n] - B["logits"][:n]).max()), same_tokens=fd is None, first_diff=fd)
if fd is not None:
    out["gap_at_diff"] = float(B["logits"][fd][ta[fd]] - B["logits"][fd].max())
print(json.dumps(out))
