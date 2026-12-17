"""Summary of long_eval.py results (JSONL): per length and arm, RULER score per task and overall (mean of task means),
agreement with the exact read's own answers where exact exists (per item: same score / same prediction), PG-19 PPL and
mean NLL per token, paired NLL differences (per token, same sequence) against a reference arm, time and memory.

    python experiments/mercurius05/long_eval_summary.py logs/eval_long/results.jsonl [--ref exact] [--json]
"""
import argparse
import json
import math
from collections import defaultdict

ap = argparse.ArgumentParser()
ap.add_argument("results")
ap.add_argument("--json", action="store_true")
a = ap.parse_args()
R = [json.loads(l) for l in open(a.results) if l.strip()]
last = {}
for r in R:                                             # the last record per (arm, task, L, rtask, index)
    last[(r["arm"], r["task"], r["L"], r.get("rtask"), r["index"])] = r
R = list(last.values())
out = {}
for L in sorted({r["L"] for r in R}):
    arms = sorted({r["arm"] for r in R if r["L"] == L})
    ref = "exact" if "exact" in arms else "fovea" if "fovea" in arms else None
    for arm in arms:
        rs = [r for r in R if r["L"] == L and r["arm"] == arm]
        ru = [r for r in rs if r["task"] == "ruler"]
        pg = [r for r in rs if r["task"] == "pg19"]
        s = {"n_ruler": len(ru), "n_pg19": len(pg)}
        if ru:
            by = defaultdict(list)
            for r in ru:
                by[r["rtask"]].append(r["score"])
            s["ruler_by_task"] = {t: round(sum(v) / len(v), 1) for t, v in sorted(by.items())}
            s["ruler_mean"] = round(sum(sum(v) / len(v) for v in by.values()) / len(by), 2)
            if ref and arm != ref:
                rr = {(r["rtask"], r["index"]): r for r in R if r["L"] == L and r["arm"] == ref and r["task"] == "ruler"}
                pair = [(r, rr[(r["rtask"], r["index"])]) for r in ru if (r["rtask"], r["index"]) in rr]
                if pair:
                    s[f"vs_{ref}"] = {"items": len(pair),
                                      "same_score": sum(x["score"] == y["score"] for x, y in pair),
                                      "same_pred": sum(x["pred"] == y["pred"] for x, y in pair),
                                      "score_diff_mean": round(sum(x["score"] - y["score"] for x, y in pair) / len(pair), 2)}
        if pg:
            nll = [x for r in pg for x in r["nll"]]
            s["pg19_mean_nll"] = round(sum(nll) / len(nll), 5)
            s["pg19_ppl"] = round(math.exp(sum(nll) / len(nll)), 3)
            s["pg19_ppl_per_seq"] = {r["index"]: round(r["ppl"], 3) for r in sorted(pg, key=lambda r: r["index"])}
            if ref and arm != ref:
                rp = {r["index"]: r for r in R if r["L"] == L and r["arm"] == ref and r["task"] == "pg19"}
                d = [x - y for r in pg if r["index"] in rp for x, y in zip(r["nll"], rp[r["index"]]["nll"])]
                if d:
                    m = sum(d) / len(d)
                    sd = math.sqrt(sum((x - m) ** 2 for x in d) / max(1, len(d) - 1))
                    s[f"pg19_dnll_vs_{ref}"] = {"tokens": len(d), "mean": round(m, 5), "se": round(sd / math.sqrt(len(d)), 5)}
        keys = ("prefill_s", "ms_per_token", "prefill_peak_MiB", "decode_peak_MiB", "pinned_host_MiB", "host_peak_rss_GiB")
        s["cost_median"] = {k: sorted(r[k] for r in rs)[len(rs) // 2] for k in keys}
        s["pcie_per_step_example"] = rs[0].get("pcie_per_step")
        out[f"{L}/{arm}"] = s
if a.json:
    print(json.dumps(out, indent=1))
else:
    for k, s in out.items():
        print(k, json.dumps(s))
