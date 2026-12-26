"""One streamed /completion request to llama-server.  Reads /proc/diskstats at the first generated token and
at the end, so the NVMe bytes of the decode are separate from those of the prefill."""
import json
import sys
import time
import urllib.request

url, textfile, n, dev = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4]


def read_gb():
    for line in open("/proc/diskstats"):
        f = line.split()
        if f[2] == dev:
            return int(f[5]) * 512 / 1e9


prompt = open(textfile, "rb").read()[20000:22000].decode("utf-8", "ignore")
body = dict(prompt=prompt, n_predict=n, temperature=0, ignore_eos=True, cache_prompt=False, stream=True)
g0, t0 = read_gb(), time.time()
g1 = t1 = None
last = {}
req = urllib.request.Request(url, json.dumps(body).encode(), {"Content-Type": "application/json"})
for line in urllib.request.urlopen(req, timeout=540):
    if line.startswith(b"data: "):
        d = json.loads(line[6:])
        if g1 is None:
            g1, t1 = read_gb(), time.time()
        if d.get("stop"):
            last = d
g2 = read_gb()
tm = last["timings"]
gen = tm["predicted_n"] - 1
print(f"prompt_n {tm['prompt_n']} prefill_tok/s {tm['prompt_per_second']:.1f} gen_n {tm['predicted_n']} "
      f"decode_tok/s {tm['predicted_per_second']:.2f} nvme_prefill_GB {g1 - g0:.1f} nvme_decode_GB {g2 - g1:.1f} "
      f"nvme_decode_MB_per_tok {(g2 - g1) / gen * 1000:.0f} ttft_s {t1 - t0:.1f}")
