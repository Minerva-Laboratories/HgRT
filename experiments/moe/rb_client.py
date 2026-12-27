"""Replays the RainBench agent's request pattern against an OpenAI-compatible server (stream=false, tools, one growing
conversation): a ~32K-token system prompt with 15 function tools (the same in every conversation), then turns of
user observation -> assistant (thinking + one tool call, parallel_tool_calls=false) -> tool result, appended only,
until --until tokens; then a fresh conversation with the same system prompt (its prefix must come from the cache).

    rb_client.py URL BOOK.txt OUT.jsonl [--until 150000] [--sys 32000] [--conversations 1] [--max-tokens 1024]
                 [--server-pid PID]

Per request: prompt / completion / cached tokens, wall time, the server's prefill_s / decode tok/s (x_hgrt), whether
the reply is one tool call whose arguments parse against the tool's schema, server RSS (with --server-pid), CPU temp."""
import argparse
import glob
import json
import random
import time
import threading
import urllib.request

ap = argparse.ArgumentParser()
ap.add_argument("url")
ap.add_argument("book")
ap.add_argument("out")
ap.add_argument("--until", type=int, default=150000)
ap.add_argument("--sys", type=int, default=32000, help="system prompt tokens (approx.)")
ap.add_argument("--conversations", type=int, default=1)
ap.add_argument("--max-tokens", type=int, default=1024)
ap.add_argument("--first-obs-chars", type=int, default=6000, help="first observation size (a short soak starts near --until)")
ap.add_argument("--max-turns", type=int, default=0, help="stop after this many turns (0: at --until)")
ap.add_argument("--server-pid", type=int, default=0)
ap.add_argument("--temperature", type=float, default=0.6)
ap.add_argument("--long-arg-turn", type=int, default=1,
                help="at this turn, ask for one long play program (RainBench's longest argument is 11.8K chars)")
ap.add_argument("--no-constrain", action="store_true", help="send x_constrain=false (server's tool constraint off)")
a = ap.parse_args()
book = open(a.book).read()
rng = random.Random(0)
k10 = next(p for p in glob.glob("/sys/class/hwmon/hwmon*") if open(p + "/name").read().strip() == "k10temp")

S = lambda d: {"type": "string", "description": d}
N = lambda d: {"type": "number", "description": d}
TOOLS = [{"type": "function", "function": {"name": "play", "description": "Run a Python program that controls the slugcat "
          "for a while. The program uses the game API described in the system prompt.",
          "parameters": {"type": "object", "properties": {
              "plan": S("what the program tries to do and why"),
              "risk": {"type": "object", "description": "risk assessment", "properties": {
                  "danger": S("the main danger"), "hurt": N("probability of getting hurt, 0..1"),
                  "die": N("probability of dying, 0..1")}, "required": ["danger", "hurt", "die"]},
              "program": S("Python source of the program")}, "required": ["plan", "risk", "program"]}}}]
for name, desc, props in [("look", "Describe the current room.", {}), ("map", "Show the region map.", {}),
                          ("inventory", "List held items.", {}), ("status", "Food, karma, cycle timer.", {}),
                          ("recall", "Search earlier notes.", {"query": S("what to look for")}),
                          ("note", "Write a note for later.", {"text": S("the note")}),
                          ("wait", "Wait some seconds.", {"seconds": N("how long")}),
                          ("goto", "Path to a room by name.", {"room": S("room name")}),
                          ("throw", "Throw the held item.", {"direction": S("left/right/up/down")}),
                          ("eat", "Eat the held item.", {}), ("grab", "Grab a nearby item.", {"item": S("item name")}),
                          ("hide", "Hide in a shelter or pipe.", {}), ("sleep", "Sleep in a shelter.", {}),
                          ("scan", "Scan for creatures.", {"radius": N("tiles")})]:
    TOOLS.append({"type": "function", "function": {"name": name, "description": desc, "parameters": {
        "type": "object", "properties": props, "required": list(props)}}})
assert len(TOOLS) == 15
SYSTEM = ("You are an agent playing Rain World through a Python API. Game manual and API reference follow.\n\n"
          + book[: 4 * a.sys])


def post(body):
    req = urllib.request.Request(a.url + "/v1/chat/completions", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    t = time.time()
    with urllib.request.urlopen(req, timeout=3600) as r:
        out = json.loads(r.read())
    return out, time.time() - t


def valid(msg):
    calls = msg.get("tool_calls") or []
    if len(calls) != 1:
        return False, f"{len(calls)} calls"
    f = calls[0]["function"]
    spec = next((t["function"] for t in TOOLS if t["function"]["name"] == f["name"]), None)
    if spec is None:
        return False, "unknown tool " + f["name"]
    try:
        args = json.loads(f["arguments"])
    except ValueError as e:
        return False, f"arguments not JSON: {e}"
    miss = [k for k in spec["parameters"].get("required", []) if k not in args]
    if miss:
        return False, f"missing {miss}"
    if f["name"] == "play":
        r = args["risk"]
        if not isinstance(r, dict) or not all(k in r for k in ("danger", "hurt", "die")):
            return False, "risk malformed"
        if not isinstance(args["program"], str):
            return False, "program not a string"
    return True, f["name"]


def rss():
    if not a.server_pid:
        return None
    st = dict(l.split(":", 1) for l in open(f"/proc/{a.server_pid}/status"))
    return round(int(st["VmRSS"].split()[0]) / 1e6, 2)


def memavail():
    for l in open("/proc/meminfo"):
        if l.startswith("MemAvailable"):
            return round(int(l.split()[1]) / 1e6, 2)


MIN = [None]                                       # lowest MemAvailable (GB) since the last request row, 1 s samples


def _mem_watch():
    while True:
        m = memavail()
        MIN[0] = m if MIN[0] is None else min(MIN[0], m)
        time.sleep(1)


threading.Thread(target=_mem_watch, daemon=True).start()
pos = 4 * a.sys
for conv in range(a.conversations):
    msgs = [{"role": "system", "content": SYSTEM},
            {"role": "user", "content": "New cycle. You wake in a shelter. Observation:\n" + book[pos: pos + a.first_obs_chars]}]
    pos += a.first_obs_chars
    turn = 0
    while True:
        long_turn = turn == a.long_arg_turn
        if long_turn:
            msgs.append({"role": "user", "content": "Now call play with one complete, long program: about 300 lines "
                         "(12000 characters) of Python with helper functions, string literals with quotes and "
                         "backslashes, comments and a main loop. Fill in plan and risk too."})
        body = dict(model="local", messages=msgs, tools=TOOLS, tool_choice="auto", parallel_tool_calls=False,
                    stream=False, max_tokens=8192 if long_turn else a.max_tokens, temperature=a.temperature, seed=turn)
        if a.no_constrain:
            body["x_constrain"] = False
        out, wall = post(body)
        m = out["choices"][0]["message"]
        u = out["usage"]
        ok, why = valid(m)
        x = out.get("x_hgrt", {})
        row = dict(conv=conv, turn=turn, wall_s=round(wall, 1), prompt=u["prompt_tokens"], completion=u["completion_tokens"],
                   cached=u.get("prompt_tokens_details", {}).get("cached_tokens"), prefill_s=x.get("prefill_s"),
                   prefilled=x.get("prefilled_tokens"), rollbacks=x.get("rollbacks"), decode_tok_s=x.get("decode_tok_s"),
                   finish=out["choices"][0]["finish_reason"], tool_ok=ok, tool=why, rss_GB=rss(),
                   memavail_GB=memavail(), memavail_min_GB=MIN[0], host_slots=x.get("host_slots"),
                   context=x.get("context"),
                   arg_chars=max((len(c["function"]["arguments"]) for c in m.get("tool_calls") or []), default=0),
                   constraint_fallbacks=x.get("constraint_fallbacks"), long_arg_turn=long_turn,
                   cpu_C=int(open(k10 + "/temp1_input").read()) / 1000)
        MIN[0] = None                              # the next row's minimum covers its own request only
        print(json.dumps(row), flush=True)
        with open(a.out, "a") as f:
            f.write(json.dumps(row) + "\n")
        msgs.append({k: v for k, v in m.items() if k in ("role", "content", "tool_calls", "reasoning_content")})
        size = 1200 if rng.random() < 0.8 else rng.choice([4000, 12000, 37000])     # tool result chars
        if m.get("tool_calls"):
            msgs.append({"role": "tool", "tool_call_id": m["tool_calls"][0]["id"], "content": book[pos: pos + size]})
        else:
            msgs.append({"role": "user", "content": "Continue. Observation:\n" + book[pos: pos + size]})
        pos += size
        if rng.random() < 0.3:                                   # a fresh observation now and then (~2K tokens)
            msgs.append({"role": "user", "content": "Observation:\n" + book[pos: pos + 8000]})
            pos += 8000
        turn += 1
        if u["prompt_tokens"] + u["completion_tokens"] >= a.until or (a.max_turns and turn >= a.max_turns):
            break
