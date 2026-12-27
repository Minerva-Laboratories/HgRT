"""RainBench soak: the MoE server in RainBench mode (--preset rainbench + any extra server flags) and the replay client
(rb_client.py: tools, one conversation growing by appends, 32K system prompt, a long play argument at turn 1) in one
job. Reports go to OUT.jsonl (one row per request) and OUT.server.log; the server is stopped at the end.

    rb_soak.py MODEL BOOK OUT.jsonl [--until 150000] [--conversations 1] [--port 8093] [-- server flags ...]"""
import argparse
import os
import subprocess
import sys
import time
import urllib.request

ap = argparse.ArgumentParser()
ap.add_argument("model")
ap.add_argument("book")
ap.add_argument("out")
ap.add_argument("--until", type=int, default=150000)
ap.add_argument("--client", default="", help="extra rb_client flags, one string (e.g. \"--first-obs-chars 400000 --max-turns 15\")")
ap.add_argument("--conversations", type=int, default=1)
ap.add_argument("--port", type=int, default=8093)
ap.add_argument("server", nargs=argparse.REMAINDER, help="after --: extra server flags")
a = ap.parse_args()
here = os.path.dirname(os.path.abspath(__file__))
extra = [x for x in a.server if x != "--"]
log = open(a.out + ".server.log", "w")
srv = subprocess.Popen([sys.executable, "-m", "hgrt.serve.moe", "--model", a.model, "--preset", "rainbench",
                        "--port", str(a.port)] + extra, stdout=log, stderr=subprocess.STDOUT)
url = f"http://127.0.0.1:{a.port}"
try:
    t0 = time.time()
    while True:
        if srv.poll() is not None:
            sys.exit(f"server exited ({srv.returncode}); see {a.out}.server.log")
        try:
            urllib.request.urlopen(url + "/health", timeout=5)
            break
        except OSError:
            time.sleep(5)
    print(f"server up in {time.time() - t0:.0f} s", flush=True)
    rc = subprocess.call([sys.executable, os.path.join(here, "rb_client.py"), url, a.book, a.out, "--until", str(a.until),
                          "--conversations", str(a.conversations), "--server-pid", str(srv.pid)] + a.client.split())
    print("client rc", rc, flush=True)
finally:
    srv.terminate()
    try:
        srv.wait(60)
    except subprocess.TimeoutExpired:
        srv.kill()
