"""Long-run soak through the server backend (the RainBench serving profile): one growing conversation, each turn about
--turn-in new tokens of user text (a PG-19 book, in order) and up to --max-new reply tokens, until --until tokens.

    soak.py MODEL_DIR BOOK.txt OUT.jsonl [--turns 50] [--turn-in 2000] [--max-new 600] [--until 150000] [--ctx 163840]
            [--host-slots N] [--cpu-threads N] [--set name=value ...]

Per turn: prompt tokens, tokens prefilled vs reused (the cache must be reused: only the new turn and the re-rendered
tail are prefilled), prefill s, decode tok/s, rollbacks, process RSS / anonymous, free VRAM, expert slots, CPU
package temperature (k10temp), NVMe MB read.  Memory must stay flat (no leak), prefill per turn bounded."""
import argparse
import glob
import json
import time

import torch

from hgrt.moe.engine import MoeConfig
from hgrt.serve.moe import MoeBackend

ap = argparse.ArgumentParser()
ap.add_argument("model")
ap.add_argument("book")
ap.add_argument("out")
ap.add_argument("--turns", type=int, default=50)
ap.add_argument("--turn-in", type=int, default=2000)
ap.add_argument("--max-new", type=int, default=600)
ap.add_argument("--until", type=int, default=150000)
ap.add_argument("--ctx", type=int, default=163840)
ap.add_argument("--host-slots", type=int, default=48)
ap.add_argument("--cpu-threads", type=int, default=2)
ap.add_argument("--think", action="store_true")
ap.add_argument("--set", nargs="*", default=[])
a = ap.parse_args()
STR = ("cpu_kernel", "host_policy", "prefill_experts")
kw = {k: (v if k in STR else float(v) if "." in v else int(v)) for k, v in (s.split("=") for s in a.set)}
be = MoeBackend(a.model, ctx=a.ctx, mc=MoeConfig(host_slots=a.host_slots, cpu_threads=a.cpu_threads, **kw))
R = be.runner
book = open(a.book).read()
k10 = next(p for p in glob.glob("/sys/class/hwmon/hwmon*") if open(p + "/name").read().strip() == "k10temp")


def disk():
    for line in open("/proc/diskstats"):
        f = line.split()
        if f[2] == "nvme0n1":
            return int(f[5]) * 512


msgs = [{"role": "system", "content": "You are reading a long book with the user. Answer briefly."}]
pos = 0
for turn in range(a.turns):
    # about turn_in tokens of the book (4 characters a token on this text)
    piece = book[pos: pos + 4 * a.turn_in]
    pos += len(piece)
    msgs.append({"role": "user", "content": piece + "\n\nIn two sentences: what happened in this part?"})
    body = dict(messages=msgs, max_tokens=a.max_new, temperature=0.7, seed=turn,
                chat_template_kwargs={"enable_thinking": a.think})
    d0, t0 = disk(), time.time()
    r, finish, usage, info = be.generate(body)
    row = dict(turn=turn, wall_s=round(time.time() - t0, 1), nvme_GB=round((disk() - d0) / 1e9, 2),
               cpu_C=int(open(k10 + "/temp1_input").read()) / 1000, vram_free_MiB=torch.cuda.mem_get_info()[0] >> 20,
               slots=R.tiers.n_slots, host=R.host_breakdown(), finish=finish,
               **{k: info[k] for k in ("prompt_tokens", "completion_tokens", "prefill_s", "decode_s", "decode_tok_s",
                                       "reused_tokens", "prefilled_tokens", "rollbacks", "context")})
    print(json.dumps(row), flush=True)
    with open(a.out, "a") as f:
        f.write(json.dumps(row) + "\n")
    msgs.append({"role": "assistant", "content": r["content"] or "",
                 **({"reasoning_content": r["reasoning"]} if r.get("reasoning") else {})})
    if usage["total_tokens"] >= a.until:
        break
