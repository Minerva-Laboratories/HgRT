"""Logits of two run.py outputs (OUT.json.pN.npy), position by position.  python compare.py A.json B.json"""
import os
import sys

import numpy as np

for j in range(3):
    fa, fb = (f"{p}.p{j}.npy" for p in sys.argv[1:3])
    if not (os.path.exists(fa) and os.path.exists(fb)):
        continue
    a, b = np.load(fa, mmap_mode="r"), np.load(fb, mmap_mode="r")
    n = min(len(a), len(b))
    d, mism = [], []
    for i in range(n):
        top = np.argsort(-a[i])[:5]
        la = a[i] - a[i].max()
        lb = b[i] - b[i].max()
        la, lb = la - np.log(np.exp(la).sum()), lb - np.log(np.exp(lb).sum())
        d.append(np.abs(la[top] - lb[top]).max())
        if a[i].argmax() != b[i].argmax():
            mism.append((i, round(float(la[top[0]] - la[top[1]]), 4)))
    print(f"prompt {j}: top-5 logprob |diff| mean {np.mean(d):.5f} max {np.max(d):.5f}; argmax differs at "
          f"{len(mism)}/{n}" + (f" (position, top-2 margin): {mism[:8]}" if mism else ""))
