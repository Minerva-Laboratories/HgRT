"""Stock llama.cpp reference on the same GGUF: greedy tokens with top logprobs for prompts.json, then
llama-perplexity on a text file.  Best stock arm: --n-cpu-moe 40 --moe-cache 2800.

    python ref.py OUT.json MODEL_DIR PPL.txt [n_predict]"""
import glob, json, os, re, subprocess, sys, time, urllib.request

from tokenizers import Tokenizer

out, mdir, ppl = sys.argv[1:4]
n = int(sys.argv[4]) if len(sys.argv) > 4 else 64
B = os.environ.get("LLAMA_BIN", "/media/alex/EXT_DISK/builds/llama-mercurius/bin")
gguf, = glob.glob(mdir + "/*.gguf")
tok = Tokenizer.from_file(mdir + "/tokenizer.json")
prompts = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "prompts.json")))
env = dict(os.environ, LD_LIBRARY_PATH=B, GGML_CUDA_MOE_CACHE_RESERVE_MB="300")
common = ["-m", gguf, "-ngl", "99", "--n-cpu-moe", "40", "--moe-cache", "2800", "--no-repack", "--fit", "off",
          "-t", "6", "-fa", "on"]
res = dict(n=n, runs=[])


def disk():
    for line in open("/proc/diskstats"):
        f = line.split()
        if f[2] == "nvme0n1":
            return int(f[5]) * 512


log = open(out + ".server.log", "w")
srv = subprocess.Popen([B + "/llama-server", *common, "-c", "2048", "-np", "1", "-tb", "6", "--poll", "0",
                        "--no-warmup", "--port", "8097", "--host", "127.0.0.1"], env=env, stdout=log, stderr=log)
try:
    while True:
        try:
            urllib.request.urlopen("http://127.0.0.1:8097/health", timeout=2)
            break
        except Exception:
            assert srv.poll() is None, "server died"
            time.sleep(2)
    for text in prompts:
        ids = tok.encode(text, add_special_tokens=False).ids
        body = dict(prompt=ids, n_predict=n, temperature=0, ignore_eos=True, cache_prompt=False, n_probs=5,
                    return_tokens=True)
        d0 = disk()
        r = json.load(urllib.request.urlopen(urllib.request.Request(
            "http://127.0.0.1:8097/completion", json.dumps(body).encode(), {"Content-Type": "application/json"}),
            timeout=900))
        tm = r["timings"]
        res["runs"].append(dict(ids=ids, tokens=r["tokens"], probs=r["completion_probabilities"], timings=tm,
                                nvme_bytes=disk() - d0))
        print(f"prompt {len(ids)} tok: prefill {tm['prompt_per_second']:.1f} tok/s, decode "
              f"{tm['predicted_per_second']:.2f} tok/s, nvme {(disk() - d0) / 1e9:.1f} GB")
    print(subprocess.run(["grep", "VmRSS\\|RssAnon", f"/proc/{srv.pid}/status"], capture_output=True, text=True).stdout)
    print("vram_MiB", subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader"],
                                     capture_output=True, text=True).stdout.strip())
    json.dump(res, open(out, "w"))
finally:
    srv.terminate()
    srv.wait()

p = subprocess.run([B + "/llama-perplexity", *common, "-c", "512", "-b", "512", "-ub", "512", "-f", ppl],
                   env=env, capture_output=True, text=True)
txt = p.stdout + p.stderr
m = re.findall(r"Final estimate: PPL = ([0-9.]+)", txt) or re.findall(r"\[\d+\]([0-9.]+),", txt)
assert m, txt[-3000:]
res["ppl"] = float(m[-1])
res["ppl_tokens"] = len(tok.encode(open(ppl).read(), add_special_tokens=False).ids)
json.dump(res, open(out, "w"))
print("llama.cpp perplexity", res["ppl"], "text tokens", res["ppl_tokens"], "n_ctx 512")
