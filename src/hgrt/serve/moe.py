"""Chat server and chat loop for Qwen3.5 / 3.6 MoE on hgrt.moe (streamed experts), one conversation at a time.

    python -m hgrt.serve.moe --model DIR [--port 8083] [--ctx 16384]     # OpenAI-compatible server
    python -m hgrt.serve.moe --model DIR --chat                          # terminal chat

DIR: config.json, tokenizer files, chat_template.jinja, generation_config.json and the .gguf (or a link to it).
Endpoints, prompt rendering, streaming and reply parsing are hgrt.serve.server's; this module adds the MoE engine,
its session (incremental prefill, rollback to saved states) and repetition_penalty / stop strings.
"""
import argparse
import json
import os
import sys
import threading
import time
from http.server import ThreadingHTTPServer

import numpy as np
import torch

from ..moe.engine import MoeConfig, MoeRunner
from .server import Backend, ContextFull, make_handler
from .session import sample

IM_START = "<|im_start|>"
# --preset lowmem: a small host footprint (about 6 GB in all, few CPU threads) for one long conversation (32K to 150K+,
# about 2K tokens appended per turn) on a machine that is also running other work.
# prefill_chunk 2048: an append costs ~2 expert passes (each streams ~all experts) instead of ~5 at 512.
LOWMEM = dict(host_slots=8, host_floor_gb=6.0, cpu_threads=2, ctx=184320, prefill_chunk=2048, summary_bits=32,
              mtp=None)
# Adaptive host pool: starts at 8 experts per layer and keeps MemAvailable >= 6 GB (shrinks by the deficit, grows one
# slot after 3 checks above 6.5 GB).  In 150K-token runs, 16 fixed slots gave RSS 5.7 GB and 5.0-5.3 tok/s decode;
# 3 slots about 1 GB less RSS and about a third slower decode.
STATES = 4                                  # saved recurrent states kept (about 31 MB of host memory each)


class MoeSession:
    """The tokens the engine holds. K/V rows are positional, the Gated DeltaNet states are not: rolling back needs a
    saved state. States are saved at the prefill-chunk boundary at or before the last <|im_start|> of every prompt (the
    next turn's rendering departs from the cache after it: the template drops earlier reasoning) and at the prompt's
    end.  Saving at a chunk boundary keeps the prefill's chunks (and so its numerics) those of the prompt fed whole."""

    def __init__(self, runner, boundary_id):
        self.r, self.boundary_id = runner, boundary_id
        self.reset()
        self.stats = {"prefilled": 0, "reused": 0, "rollbacks": 0}
        self.keep_last = 0                    # hidden states of the last positions kept for the MTP head (spec)
        self.last_snap = None

    def reset(self):
        self.tokens, self.states = [], {}
        self.pinned = None                    # state at the end of the first message (system prompt + tools)
        self.kv = None                        # a saved K/V state to restore at the next prefill (after a rollback)
        self.lin = None                       # state after self.tokens (the decoder's buffers once decoding)

    def _save(self, p, pin=False):
        """the state at p = len(self.tokens), kept in host memory; pin: never evicted (the shared system prefix)"""
        self.states[p] = _move(self.lin.clone(), "cpu"), self.r.kv_state()
        if pin:
            self.pinned = p
        while len(self.states) > STATES + (self.pinned in self.states):
            del self.states[min(k for k in self.states if k != self.pinned)]

    def _rollback_ok(self, k):
        from ..moe import kvstore
        kv = self.states[k][1] or {}                    # the saved state's compressed length is where a load cuts
        return all(kvstore.rollback_ok(c, kvstore.cut(kv[i]) if i in kv else k)
                   for i, c in (getattr(self.r, "comp", None) or {}).items())

    def _extend(self, toks, fill_vram=True):
        n = len(self.tokens)
        snap = self.r.prefill(toks, past=dict(lin=self.lin, T=n, kv=self.kv) if n else None, fill_vram=fill_vram,
                              keep_last=self.keep_last)
        self.last_snap = snap
        self.kv = None
        self.tokens += toks
        self.lin = snap["lin"]
        self.stats["prefilled"] += len(toks)
        return snap

    def feed(self, prompt):
        """make the engine hold exactly `prompt` and be ready to step; -> logits of the next token (V,) fp32 numpy"""
        common = 0
        for a, b in zip(self.tokens, prompt):
            if a != b:
                break
            common += 1
        common = min(common, len(prompt) - 1)          # the last token is always fed: its logits are needed
        if common < len(self.tokens):
            back = max((k for k in self.states if k <= common and self._rollback_ok(k)), default=0)
            lin = None
            if back:
                lin, self.kv = _move(self.states[back][0].clone(), "cuda"), self.states[back][1]
            self.states = {k: v for k, v in self.states.items() if k <= back}
            if self.pinned not in self.states:
                self.pinned = None
            self.tokens, self.lin = self.tokens[:back], lin
            self.stats["rollbacks"] += 1
        n = n0 = len(self.tokens)
        self.stats["reused"] += n
        C = getattr(self.r.mc, "prefill_chunk", 1)
        first = next((i for i in range(1, len(prompt)) if prompt[i] == self.boundary_id), None)
        if first is not None and first // C * C > max(n, 0) and self.pinned is None:
            f = first // C * C                         # the system prompt and tools: shared by every conversation
            self._extend(prompt[n:f], fill_vram=False)
            self._save(f, pin=True)
            for c in (getattr(self.r, "comp", None) or {}).values():
                if hasattr(c, "pin_contiguous"):
                    c.pin_contiguous(f)                # glance: the prefix's last window stays contiguous
            n = len(self.tokens)
        b = max((i for i in range(max(n, 1), len(prompt)) if prompt[i] == self.boundary_id), default=None)
        if b is not None:                              # saved at the chunk boundary at or before it: a prefill cut
            b = b // self.r.mc.prefill_chunk * self.r.mc.prefill_chunk     # there chunks the prompt as one fed whole
            if b <= n:
                b = None
        if b is not None:
            if b > n:
                self._extend(prompt[n:b], fill_vram=False)       # the VRAM set is picked once, from the whole prompt
            if b not in self.states:
                self._save(b)
        whole = len(self.tokens) > n0
        snap = self._extend(prompt[len(self.tokens):], fill_vram="force" if whole else True)
        self._save(len(self.tokens))
        self.r.start(snap)
        self.lin = self.r.lin                          # steps update these buffers in place
        return snap["last_logits"]

    def step(self, tok):
        lg = self.r.step(tok, len(self.tokens))
        self.tokens.append(tok)
        return lg


def _move(lin, device):
    for l in lin.layers.values():
        l.conv_states[0] = l.conv_states[0].to(device)
        l.recurrent_states[0] = l.recurrent_states[0].to(device)
    return lin


def _stop_hold(text, stops):
    """characters at the end of text that may be the start of a stop string (held back from the stream)"""
    return max((k for s in stops for k in range(1, len(s)) if text.endswith(s[:k])), default=0)


class MoeBackend(Backend):
    template_preserves_thinking = True

    def __init__(self, model, name="qwen3.6-35b-a3b", ctx=16384, mc=None, log=None, preserve_thinking=True, mtp=None,
                 mtp_k="auto", constrain=True, *, mtp_ordered=False):
        if mtp_ordered and not mtp:
            raise ValueError("ordered verification requires an MTP head")
        from transformers import AutoTokenizer
        self.log, self.slots, self.name, self.k = log, 1, name, 0
        self.preserve_thinking = preserve_thinking
        self.tok = AutoTokenizer.from_pretrained(model)
        mc = mc or MoeConfig()
        mc.ctx = ctx
        t0 = time.time()
        self.runner = MoeRunner(model, mc)
        self.engine = argparse.Namespace(Tmax=-(-ctx // 128) * 128)       # what the handler reads
        self.lock = threading.Lock()
        with open(os.path.join(model, "generation_config.json")) as f:
            g = json.load(f)
        eos = g.get("eos_token_id", [])
        self.stop_ids = set(eos if isinstance(eos, list) else [eos])
        self.defaults = dict(temperature=g.get("temperature", 1.0), top_p=g.get("top_p", 0.95),
                             top_k=g.get("top_k", 20), min_p=0.0, presence_penalty=0.0, repetition_penalty=1.0,
                             repetition_last_n=64)
        self.session = MoeSession(self.runner, self.tok.convert_tokens_to_ids(IM_START))
        self.constrain = constrain
        self.tool_call_id = self.tok.convert_tokens_to_ids("<tool_call>")
        self._pieces = {}
        self.spec = None
        if mtp:                                          # speculative decoding with the MTP head
            from ..moe.mtp import MTPHead
            from ..moe.spec import Speculator
            self.spec = Speculator(self.runner, MTPHead(self.runner, mtp, cpu_threads=mc.cpu_threads),
                                   mtp_k, ordered=mtp_ordered)
            self.session.keep_last = 1024
        print(f"loaded in {time.time() - t0:.1f} s", file=sys.stderr, flush=True)

    def render(self, body):
        """history rendered with every turn's reasoning kept (preserve_thinking, a variable of this template): the
        prompt then only grows turn to turn and the cache is reused whole.  --no-preserve-thinking: the template's own
        rule (earlier reasoning dropped, so the cache is rolled back to before the first changed turn)."""
        kw = dict(body.get("chat_template_kwargs") or {})
        kw.setdefault("preserve_thinking", self.preserve_thinking)
        return super().render(dict(body, chat_template_kwargs=kw))

    def sampling(self, body, thinking):
        p = dict(self.defaults)
        for k, v in self.defaults.items():
            if body.get(k) is not None:
                p[k] = int(body[k]) if k in ("top_k", "repetition_last_n") else float(body[k])
        if body.get("repeat_penalty") is not None:          # llama.cpp's name
            p["repetition_penalty"] = float(body["repeat_penalty"])
        stop = body.get("stop") or []
        p["stop"] = [s for s in ([stop] if isinstance(stop, str) else stop) if s]
        p["stop_after"] = ["</tool_call>"] if body.get("tools") and body.get("parallel_tool_calls") is False else []
        # schema-constrained tool calls (default on with tools; x_constrain=false in the body or --no-constrain: off)
        con = body.get("x_constrain")
        if body.get("tools") and (self.constrain if con is None else bool(con)):
            p["tools"], p["thinking"] = body["tools"], thinking
        return p

    def pick(self, logits, p, seen, generator, banned):
        lg = torch.from_numpy(logits)
        r, last = p["repetition_penalty"], p["repetition_last_n"]
        if banned or (r != 1.0 and seen):
            lg = lg.clone()
            if banned:
                lg[list(banned)] = float("-inf")
            if r != 1.0 and seen:                          # as llama.cpp / HF, over the last repetition_last_n replies
                ids = torch.tensor(sorted(set(seen[-last:] if last > 0 else seen)))
                v = lg[ids]
                lg[ids] = torch.where(v > 0, v / r, v * r)
        pres = p["presence_penalty"]
        return sample(lg, p["temperature"], p["top_p"], p["top_k"], p["min_p"], pres,
                      torch.tensor(sorted(set(seen)), dtype=torch.long) if pres and seen else None, generator)

    def _piece(self, t):
        s = self._pieces.get(t)
        if s is None:
            s = self._pieces[t] = self.tok.decode([t])
        return s

    def _dist(self, logits, p, seen):
        """the sampling distribution pick() draws from: (token ids, probabilities), or (argmax, None) at temperature 0"""
        lg = torch.from_numpy(logits).float()
        r, last = p["repetition_penalty"], p["repetition_last_n"]
        if r != 1.0 and seen:
            lg = lg.clone()
            ids = torch.tensor(sorted(set(seen[-last:] if last > 0 else seen)))
            v = lg[ids]
            lg[ids] = torch.where(v > 0, v / r, v * r)
        if p["presence_penalty"] and seen:
            lg = lg.clone()
            lg[torch.tensor(sorted(set(seen)))] -= p["presence_penalty"]
        if p["temperature"] <= 0:
            return int(torch.argmax(lg)), None
        k = p["top_k"]
        vals, idx = torch.topk(lg, min(k, lg.numel())) if k and k > 0 else torch.sort(lg, descending=True)
        q = torch.softmax(vals / p["temperature"], -1)
        if p["min_p"] and p["min_p"] > 0:
            q = q * (q >= p["min_p"] * q[0])
        if p["top_p"] and p["top_p"] < 1:
            c = torch.cumsum(q, -1)
            q = q * ((c - q) < p["top_p"] * c[-1])
        return idx, q / q.sum()

    def _accept(self, logits, p, seen, gen, d):
        """speculative sampling with a one-token draft d: accepted with probability P(d); otherwise a token from P with
        d removed (renormalised).  The output is distributed as P exactly (greedy: accepted iff d is the argmax)."""
        idx, q = self._dist(logits, p, seen)
        if q is None:
            return idx == d, idx
        hit = (idx == d).nonzero()
        pd = float(q[hit[0, 0]]) if len(hit) else 0.0
        if pd > 0 and float(torch.rand(1, generator=gen)) < pd:
            return True, d
        if len(hit):
            q = q.clone()
            q[hit[0, 0]] = 0
        if float(q.sum()) <= 0:
            return False, int(idx[0])
        return False, int(idx[torch.multinomial(q / q.sum(), 1, generator=gen)])

    def _constrain(self, logits, p, toks):
        """tool-call structure / schema mask (constrain.py) once a <tool_call> has opened after the reasoning"""
        tc = p.get("_tc")
        if tc is None or self.tool_call_id not in toks:
            return logits
        text = self.tok.decode(toks)
        if p.get("thinking") and "</think>" not in text:
            return logits
        lg = np.array(logits, np.float32, copy=True)
        return lg if tc.mask(lg, text) else logits

    def _plain(self, logits, p, gen, banned, out):
        while True:
            logits = self._constrain(logits, p, out)
            t = self.pick(logits, p, out, gen, banned if not out else ())
            yield t
            logits = self.session.step(t)

    def _spec(self, logits, p, gen, banned, out):
        """speculative decoding: the MTP head drafts k tokens, one main pass checks them; tokens one at a time"""
        S, ses = self.spec, self.session
        x = self.pick(self._constrain(logits, p, out), p, out, gen, banned)
        yield x
        snap, T = ses.last_snap, len(ses.tokens)
        S.prime(dict(snap, T=T))
        if S.auto:
            S.pol.rate = None
            S.pol.begin(T)
        drafts = S._draft(snap["hidden_last"][-1:], [x], np.asarray([T - 1]))
        pos = T
        while True:
            lg, drafts = S.verify(x, drafts, pos)
            new, m = [], 0
            for j in range(len(drafts) + 1):
                seen = out + new
                row = self._constrain(lg[j], p, seen)
                if j == len(drafts):
                    new.append(self.pick(row, p, seen, gen, ()))
                    break
                ok, tok = self._accept(row, p, seen, gen, drafts[j])
                new.append(tok)
                if not ok:
                    break
                m += 1
            S.ver.keep(m)
            S.settle(drafts, m)
            ses.tokens += [x] + drafts[:m]
            for tok in new:
                yield tok
            hraw = torch.from_numpy(S.ver.np["hraw"][:m + 1].copy()).to("cuda")
            if S.auto:
                S.pol.begin(pos + m + 1)
            drafts = S._draft(hraw, drafts[:m] + [new[-1]], np.arange(pos, pos + m + 1))
            x, pos = new[-1], pos + m + 1

    def run(self, ids, p, max_new, seed=None, on_text=None, banned=()):
        max_new = min(max_new, self.engine.Tmax - len(ids) - 1)
        if max_new <= 0:
            raise ContextFull(f"the prompt has {len(ids)} tokens: no room left in the {self.engine.Tmax}-token context")
        gen = torch.Generator()
        gen.manual_seed(int(seed) if seed is not None else int(time.time_ns() % (1 << 62)))
        stops = p["stop"]
        if p.get("tools"):
            from .constrain import ToolConstraint
            p = dict(p, _tc=ToolConstraint(p["tools"], self._piece))
        with self.lock:
            st0 = dict(self.session.stats)
            t0 = time.time()
            try:
                logits = self.session.feed(list(ids))
                t1 = time.time()
                self.runner.timing = dict(gpu_s=0.0, expert_s=0.0)
                out, off, text, sent, finish = [], [0, 0], "", 0, "length"
                toks = (self._spec if self.spec is not None else self._plain)(logits, p, gen, banned, out)
                for t in toks:
                    if t in self.stop_ids:
                        finish = "stop"
                        break
                    out.append(t)
                    prev = self.tok.decode(out[off[0]:off[1]])          # incremental detokenization
                    new = self.tok.decode(out[off[0]:])
                    if len(new) > len(prev) and not new.endswith("\ufffd"):
                        text += new[len(prev):]
                        off = [off[1], len(out)]
                    cut = min((i for i in (text.find(s) for s in stops) if i >= 0), default=-1)
                    for s in p.get("stop_after", ()):              # e.g. one tool call only: kept, then stop
                        i = text.find(s)
                        if i >= 0 and (cut < 0 or i + len(s) < cut):
                            cut = i + len(s)
                    if cut >= 0:
                        text, finish = text[:cut], "stop"
                    if on_text is not None:
                        end = len(text) if cut >= 0 else len(text) - _stop_hold(text, stops)
                        if end > sent:
                            on_text(text[sent:end])
                            sent = end
                    if cut >= 0 or len(out) >= max_new:
                        break
                toks.close()
            except (BrokenPipeError, ConnectionError, KeyboardInterrupt, ContextFull):
                raise
            except Exception:
                self.session.reset()                   # the engine's state is unknown: start over
                raise
            t2 = time.time()
            if on_text is not None and finish == "length" and len(text) > sent:
                on_text(text[sent:])
            st = {k: self.session.stats[k] - st0[k] for k in st0}
        info = {"prompt_tokens": len(ids), "completion_tokens": len(out), "prefill_s": round(t1 - t0, 3),
                "decode_s": round(t2 - t1, 3), "decode_tok_s": round((len(out) - 1) / max(t2 - t1, 1e-9), 1),
                "reused_tokens": st["reused"], "prefilled_tokens": st["prefilled"], "rollbacks": st["rollbacks"],
                "context": len(self.session.tokens), "host_slots": self.runner.tiers.host[0].capacity,
                "sampling": {k: v for k, v in p.items() if k not in ("_tc", "tools")}}
        if p.get("_tc") is not None:
            info["constraint_fallbacks"] = p["_tc"].issues
        if stops or p.get("stop_after"):
            info["text"] = text
        return out, finish, info


def chat(be, max_new, thinking, over):
    """terminal chat: /new clears the conversation, /quit leaves; Ctrl-C stops a reply."""
    msgs = []
    print("/new: new conversation, /quit: leave", file=sys.stderr)
    while True:
        try:
            line = input("\n> ")
        except (EOFError, KeyboardInterrupt):
            return
        if line in ("/quit", "/exit"):
            return
        if line == "/new":
            msgs = []
            continue
        if not line.strip():
            continue
        msgs.append({"role": "user", "content": line})
        body = dict(over, messages=msgs, max_tokens=max_new, chat_template_kwargs={"enable_thinking": thinking})
        got = []

        def on_text(d):
            got.append(d)
            print(d, end="", flush=True)
        try:
            r, finish, usage, info = be.generate(body, on_text)
        except KeyboardInterrupt:
            print("\n[interrupted]", file=sys.stderr)
            r = {"content": "".join(got).split("</think>")[-1].strip(), "reasoning": ""}
        except ContextFull as ex:
            print(f"[{ex}; /new starts over]", file=sys.stderr)
            msgs.pop()
            continue
        print()
        msgs.append({"role": "assistant", "content": r["content"],
                     **({"reasoning_content": r["reasoning"]} if r["reasoning"] else {})})


def main(argv=None):
    ap = argparse.ArgumentParser(prog="hgrt.serve.moe")
    ap.add_argument("--model", required=True)
    ap.add_argument("--name", default="qwen3.6-35b-a3b")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8083)
    ap.add_argument("--ctx", type=int, default=16384, help="context (compressed K/V: about 6 KB of VRAM per position; exact: 20 KB)")
    ap.add_argument("--host-slots", type=int, default=72, help="experts per layer in host memory (72: about 5.5 GB); "
                    "with --host-floor-gb the starting size")
    ap.add_argument("--host-floor-gb", type=float, default=0.0,
                    help="> 0: adaptive host pool keeping MemAvailable above this many GB (0: host_slots fixed; with "
                         "the lowmem preset an explicit --host-slots alone fixes the size)")
    ap.add_argument("--vram-slots", type=int, default=-1)
    ap.add_argument("--cpu-kernel", choices=["ggml", "vnni"], default="ggml")
    ap.add_argument("--cpu-threads", type=int, default=4)
    ap.add_argument("--no-sparsepage", action="store_true", help="read every page (default: the top --keep of them)")
    ap.add_argument("--no-foveakv", action="store_true", help="bf16 K/V with the model’s native query group size")
    ap.add_argument("--keep", type=float, default=0.2, help="SparsePage: fraction of the 128-token pages read")
    ap.add_argument("--exact-read", type=int, default=1024, help="attention is read exactly up to this context length")
    ap.add_argument("--log", default=None)
    ap.add_argument("--chat", action="store_true")
    ap.add_argument("--max-new", type=int, default=4096, help="--chat: longest reply")
    ap.add_argument("--no-think", action="store_true", help="--chat: thinking off")
    ap.add_argument("--temperature", type=float, default=None, help="--chat")
    ap.add_argument("--no-preserve-thinking", action="store_true",
                    help="render history by the template's own rule (earlier reasoning dropped: the cache rolls back)")
    ap.add_argument("--prefetch-profile", help="reuse a matching automatic prefetch choice from this JSON file")
    ap.add_argument("--prefetch", type=lambda x: x if x == "auto" else int(x), default=MoeConfig.prefetch,
                    help="experts per layer, auto calibrates on decode tokens, zero disables prefetch")
    ap.add_argument("--no-graph-selection", action="store_true", help="disable captured page ranking")
    ap.add_argument("--prefill-chunk", type=int, default=512, help="tokens per expert pass in the prefill")
    ap.add_argument("--summary-seed", choices=["legacy", "shared_v1"], default="legacy")
    ap.add_argument("--kv-bits", type=int, choices=range(2, 9), help="total FoveaKV shape precision per coordinate")
    ap.add_argument("--levels", type=int, choices=range(2, 9), help="number of nested code levels")
    ap.add_argument("--level-bits", type=lambda s: tuple(map(int, s.split(","))), help="bit split, e.g. 2,1,1")
    ap.add_argument("--refine-fractions", type=lambda s: tuple(map(float, s.split(","))),
                    help="context fractions after page selection, e.g. 0.10,0.05")
    ap.add_argument("--level-placement", type=lambda s: tuple(s.split(",")), help="e.g. gpu,host,nvme")
    ap.add_argument("--whole-pages", action="store_true", help="legacy full-page comparison")
    ap.add_argument("--fine-fraction", type=float, help="fraction of context refined inside selected pages")
    ap.add_argument("--legacy-scores", dest="live_page_scores", action="store_false")
    ap.add_argument("--live-page-scores", action="store_true", default=True, help="use live pages for eager score reductions")
    ap.add_argument("--summary-bits", type=int, default=32, help="Glance page summaries: 32 (fp32) or 4 (s4)")
    ap.add_argument("--native-policy", choices=["legacy", "shared_v1"], default="legacy",
                    help="native final SparsePage only. shared_v1 enables shared seeds, stable ties and decimal budgets")
    ap.add_argument("--page-read", choices=["glance", "stack"], default="glance", help="glance (final read) | stack (older SparsePage read)")
    ap.add_argument("--kv-mem", action="store_true", help="keep retired native pages or FoveaKV planes in pinned host memory")
    ap.add_argument("--native-reuse-pages", type=int, default=0,
                    help="GPU replicas per KV head per layer in native memory mode (default 0)")
    ap.add_argument("--native-stage-pages", type=int, default=0,
                    help="pages per KV head in the shared native staging buffer, 0 for automatic sizing")
    ap.add_argument("--mem-cache", type=float, default=1.5, help="legacy --whole-pages: VRAM page cache = this x the kept pages")
    ap.add_argument("--kv-tier", choices=["", "nvme"], default="",
                    help="file backing for all memory-mode levels, or whole records with --whole-pages")
    ap.add_argument("--tier-dir", default="", help="kv tier: directory of the record file (default HGRT_KV_TIER_DIR "
                                                   "or the temp dir; put it on the NVMe drive)")
    ap.add_argument("--tier-host", type=float, default=6.0, help="kv tier: host cache = this x the kept pages")
    ap.add_argument("--tier-margin", type=float, default=0.5,
                    help="kv tier: prefetch the pages of a keep x (1 + margin) selection (0: off)")
    ap.add_argument("--mtp-ordered", action="store_true", help="verify in ordinary decode order at fixed expert placement")
    ap.add_argument("--mtp", default=None, help="MTP head directory (scripts/mtp_convert.py): speculative decoding")
    ap.add_argument("--mtp-k", default="auto", help="drafted tokens per main pass, or auto (default: Speculator select=prefix; measured: ties k=2 at short context, faster at 32K)")
    ap.add_argument("--no-constrain", action="store_true",
                    help="tool requests: no schema-constrained decoding of tool calls (constrain.py)")
    ap.add_argument("--yarn", type=float, default=0.0, help="static YaRN factor (model card: 2 for ~524K, 4 for ~1M)")
    ap.add_argument("--preset", choices=["lowmem", "rainbench"], default=None,
                    help="lowmem: host memory about 6 GB in all, CPU threads 2, context 180K; explicit flags still "
                         "override (rainbench: former name of lowmem)")
    a = ap.parse_args(argv)
    if a.mtp_ordered and not a.mtp:
        ap.error("--mtp-ordered requires --mtp")
    if a.preset:
        given = {x.split("=")[0] for x in (argv if argv is not None else sys.argv[1:]) if x.startswith("--")}
        for k, v in LOWMEM.items():
            if "--" + k.replace("_", "-") not in given:
                setattr(a, k, v)
        if "--host-slots" in given and "--host-floor-gb" not in given:
            a.host_floor_gb = 0.0                      # an explicit size is a fixed size
    mc = MoeConfig(prefetch=a.prefetch, prefetch_profile=a.prefetch_profile,
                   graph_selection=not a.no_graph_selection,
                   host_slots=a.host_slots, vram_slots=a.vram_slots, cpu_kernel=a.cpu_kernel, cpu_threads=a.cpu_threads,
                   sparsepage=not a.no_sparsepage, foveakv=not a.no_foveakv, keep=a.keep, exact_read=a.exact_read)
    mc.yarn = a.yarn
    mc.native_policy, mc.native_stage_pages = a.native_policy, a.native_stage_pages
    mc.native_reuse_pages = a.native_reuse_pages
    mc.fine_fraction = a.fine_fraction
    mc.precision = a.kv_bits
    mc.levels, mc.level_bits, mc.whole_pages = a.levels, a.level_bits, a.whole_pages
    mc.refine_fractions, mc.level_placement = a.refine_fractions, a.level_placement
    mc.summary_seed, mc.legacy_scores = a.summary_seed, not a.live_page_scores
    mc.prefill_chunk, mc.summary_bits, mc.page_read = a.prefill_chunk, a.summary_bits, a.page_read
    mc.kv_mem, mc.mem_cache = a.kv_mem, a.mem_cache
    mc.kv_tier, mc.tier_dir, mc.tier_host, mc.tier_margin = a.kv_tier, a.tier_dir, a.tier_host, a.tier_margin
    if mc.kv_tier and not mc.kv_mem:
        ap.error("--kv-tier needs --kv-mem")
    mc.host_floor_gb = a.host_floor_gb
    be = MoeBackend(a.model, a.name, a.ctx, mc, a.log, preserve_thinking=not a.no_preserve_thinking, mtp=a.mtp,
                    mtp_k=a.mtp_k if a.mtp_k == "auto" else int(a.mtp_k), constrain=not a.no_constrain,
                    mtp_ordered=a.mtp_ordered)
    if a.chat:
        return chat(be, a.max_new, not a.no_think, {} if a.temperature is None else {"temperature": a.temperature})
    srv = ThreadingHTTPServer((a.host, a.port), make_handler(be))
    print(f"hgrt serve (moe): {a.name} on http://{a.host}:{a.port}, context {be.engine.Tmax}", file=sys.stderr, flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
