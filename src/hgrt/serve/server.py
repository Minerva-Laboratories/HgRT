"""OpenAI-compatible chat server for Mercurius-0.5 on HgRT (one engine, one conversation at a time).

    python -m hgrt.serve.server --model /path/to/Mercurius-0.5-4B-Preview --port 8090 [--kv foveakv --tmax 262144]

Endpoints: POST /v1/chat/completions (stream or not), POST /completion (llama.cpp raw form), GET /v1/models, GET /props,
GET /health, POST /tokenize, /detokenize, /apply-template. A prompt with no room left gets 400 exceed_context_size_error.

- Prompt: the checkpoint's own chat template (the official Qwen3.5 one) through transformers; tool-call arguments sent
  as JSON strings are parsed to objects first, as llama.cpp does, so the template renders their parameters.
- Cache: hgrt.serve.Session keeps the conversation's tokens; each request prefills only what is new (prefix reuse,
  rollback to a saved state where the prompt departs from the cache).
- Reply: sampled token by token on the engine's CUDA-graph step; stops at <|im_end|> / <|endoftext|> or max_tokens.
  Parsed by hgrt.serve.toolcalls (reasoning_content, content, tool_calls); repairs of broken tool-call markup are
  listed in the response's "x_hgrt" field and in the server log.
- Sampling defaults (when a request does not set them), from the Qwen3.5 card: thinking 0.6 / 0.95 / 20 / min_p 0 /
  presence 0 (the precise-coding preset); non-thinking 0.7 / 0.8 / 20 / 0 / presence 1.5 (the Mercurius-0.5 card's
  benchmark profile).
"""
import argparse
import json
import sys
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import torch

from .session import Session, sample
from .toolcalls import CALL_OPEN, parse_reply

PRESETS = {True: dict(temperature=0.6, top_p=0.95, top_k=20, min_p=0.0, presence_penalty=0.0),
           False: dict(temperature=0.7, top_p=0.8, top_k=20, min_p=0.0, presence_penalty=1.5)}


class ContextFull(ValueError):
    pass


class Backend:
    template_preserves_thinking = False

    def __init__(self, model, tmax, name, slots=2, kv="foveakv", glance=False, mtp=3, log=None, prefill="dense4", mtp_kv="foveakv"):
        self.log = log
        self.slots = slots
        from transformers import AutoTokenizer
        from ..mercurius_packed import PackedMercuriusEngine
        self.name = name
        self.tok = AutoTokenizer.from_pretrained(model)
        self.k = mtp
        self.engine = PackedMercuriusEngine(model, Tmax=tmax, kv=kv, mtp=mtp > 0, glance=True if glance else None,
                                            fovea_prefill=prefill if kv == "foveakv" else None, mtp_kv=mtp_kv)
        self.engine.capture(ks=tuple(range(mtp + 1)))
        self.session = Session(self.engine)
        self.lock = threading.Lock()
        self.stop_ids = {i for i in (self.tok.convert_tokens_to_ids("<|im_end|>"),
                                     self.tok.convert_tokens_to_ids("<|endoftext|>")) if i is not None}

    def render(self, body):
        msgs = json.loads(json.dumps(body["messages"]))
        for m in msgs:
            for tc in m.get("tool_calls") or []:
                f = tc.get("function", tc)
                if isinstance(f.get("arguments"), str):
                    try:
                        f["arguments"] = json.loads(f["arguments"]) if f["arguments"].strip() else {}
                    except ValueError:
                        f["arguments"] = {}
        kw = dict(body.get("chat_template_kwargs") or {})
        if not self.template_preserves_thinking:
            kw.pop("preserve_thinking", None)           # not a Qwen3.5 template variable
        thinking = kw.get("enable_thinking", True)
        text = self.tok.apply_chat_template(msgs, tools=body.get("tools") or None, add_generation_prompt=True,
                                            tokenize=False, **kw)
        return text, thinking

    def log_reply(self, ep, raw, finish, parsed):
        """every reply as generated (raw text, before parsing) to --log (JSON lines), for diagnosis."""
        if self.log is None:
            return
        rec = {"t": time.time(), "ep": ep, "finish": finish, "context": len(self.session.tokens), "raw": raw}
        if parsed is not None:
            rec["calls"] = [c["name"] + ":" + ",".join(c["arguments"]) for c in parsed["tool_calls"]]
            rec["issues"] = parsed["issues"]
        with open(self.log, "a") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    def sampling(self, body, thinking):
        p = dict(PRESETS[bool(thinking)])
        for k in p:
            if body.get(k) is not None:
                p[k] = float(body[k]) if k != "top_k" else int(body[k])
        return p

    def run(self, ids, p, max_new, seed=None, on_text=None, banned=()):
        """feed the prompt ids, sample up to max_new tokens -> (tokens, finish "stop" | "length", info)."""
        max_new = min(max_new, self.engine.Tmax - len(ids) - 1)
        if max_new <= 0:
            raise ContextFull(f"the prompt has {len(ids)} tokens: no room left in the {self.engine.Tmax}-token context")
        gen = torch.Generator(device="cuda")
        gen.manual_seed(int(seed) if seed is not None else int(time.time_ns() % (1 << 62)))
        ban = torch.tensor(sorted(set(banned)), dtype=torch.long, device="cuda") if banned else None
        t0 = time.time()
        with self.lock:
            st0 = dict(self.session.stats)
            logits = self.session.feed(ids)
            t1 = time.time()
            toks, off = [], [0, 0]                     # incremental detokenization (prefix / read offsets)

            def on_token(t):
                toks.append(t)
                if on_text is not None:                # a client that hangs up stops the generation (BrokenPipe)
                    prev = self.tok.decode(toks[off[0]:off[1]])
                    new = self.tok.decode(toks[off[0]:])
                    if len(new) > len(prev) and not new.endswith("\ufffd"):
                        on_text(new[len(prev):])
                        off[0], off[1] = off[1], len(toks)
            out, finish, spec = self.session.decode(logits, p, max_new, self.stop_ids, generator=gen, banned=ban,
                                                    k=self.k, on_token=on_token)
            t2 = time.time()
            st = {k: self.session.stats[k] - st0[k] for k in st0}
        info = {"prompt_tokens": len(ids), "completion_tokens": len(out), "prefill_s": round(t1 - t0, 3),
                "decode_s": round(t2 - t1, 3), "decode_tok_s": round(len(out) / max(t2 - t1, 1e-9), 1),
                "reused_tokens": st["reused"], "prefilled_tokens": st["prefilled"], "rollbacks": st["rollbacks"],
                "context": len(self.session.tokens), "sampling": p,
                **({"spec": spec} if spec else {})}
        return out, finish, info

    def generate(self, body, on_text=None):
        text, thinking = self.render(body)
        ids = self.tok(text, add_special_tokens=False).input_ids
        p = self.sampling(body, thinking)
        max_new = int(body.get("max_tokens") or body.get("max_completion_tokens") or 32768)
        out, finish, info = self.run(ids, p, max_new, body.get("seed"), on_text)
        raw = info.pop("text") if "text" in info else self.tok.decode(out)     # "text": cut at a stop string
        r = parse_reply(raw, body.get("tools"), thinking=bool(thinking))
        self.log_reply("chat", raw, finish, r)
        if r["tool_calls"] and finish == "stop":
            finish = "tool_calls"
        usage = {"prompt_tokens": len(ids), "completion_tokens": len(out), "total_tokens": len(ids) + len(out)}
        if "reused_tokens" in info:                    # tokens of this prompt served from the cache
            usage["prompt_tokens_details"] = {"cached_tokens": int(info["reused_tokens"])}
        info["issues"] = r["issues"]
        print(json.dumps({"t": time.strftime("%H:%M:%S"), "ep": "chat", **info, "finish": finish}), file=sys.stderr,
              flush=True)
        return r, finish, usage, info

    def complete(self, body, on_text=None):
        """llama.cpp /completion: a raw prompt string (special tokens parsed), n_predict, logit_bias [[id, false]]."""
        ids = self.tok(body.get("prompt", ""), add_special_tokens=False).input_ids
        p = self.sampling(body, True)
        n = int(body.get("n_predict", -1))
        banned = [int(b[0]) for b in body.get("logit_bias") or [] if isinstance(b, list) and len(b) == 2 and b[1] is False]
        out, finish, info = self.run(ids, p, 32768 if n < 0 else n, body.get("seed"), on_text, banned)
        print(json.dumps({"t": time.strftime("%H:%M:%S"), "ep": "completion", **info, "finish": finish}),
              file=sys.stderr, flush=True)
        text = info.pop("text") if "text" in info else self.tok.decode(out)
        self.log_reply("completion", text, finish, None)
        return text, finish, len(ids), len(out)


def _msg(r):
    m = {"role": "assistant", "content": r["content"] or None}
    if r["reasoning"]:
        m["reasoning_content"] = r["reasoning"]
    if r["tool_calls"]:
        m["tool_calls"] = [{"id": "call_" + uuid.uuid4().hex[:24], "type": "function",
                            "function": {"name": c["name"], "arguments": json.dumps(c["arguments"], ensure_ascii=False)}}
                           for c in r["tool_calls"]]
    return m


KEEPALIVE_S = 10.0                      # seconds without stream output before a keep-alive chunk


def make_handler(be):
    class H(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *a):
            pass

        def _json(self, code, obj):
            b = json.dumps(obj).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(b)))
            self.end_headers()
            self.wfile.write(b)

        def do_GET(self):
            if self.path.rstrip("/") in ("/health", ""):
                return self._json(200, {"status": "ok"})
            if self.path.startswith("/props"):
                # requests are served one at a time on one cache; id_slot is accepted and ignored, so clients that
                # use several slots (an agent and its side queries) work, at the price of re-prefill when they alternate
                return self._json(200, {"total_slots": be.slots, "n_ctx": be.engine.Tmax, "model_path": be.name})
            if self.path.startswith("/v1/models"):
                return self._json(200, {"object": "list", "data": [{"id": be.name, "object": "model", "owned_by": "hgrt",
                                                                     "meta": {"n_ctx": be.engine.Tmax}}]})
            self._json(404, {"error": "not found"})

        def do_POST(self):
            try:
                body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
            except ValueError:
                return self._json(400, {"error": {"message": "invalid JSON"}})
            try:
                if self.path == "/tokenize":
                    ids = be.tok(body.get("content", ""), add_special_tokens=False).input_ids
                    if body.get("with_pieces"):
                        return self._json(200, {"tokens": [{"id": i, "piece": be.tok.decode([i])} for i in ids]})
                    return self._json(200, {"tokens": ids})
                if self.path == "/detokenize":
                    return self._json(200, {"content": be.tok.decode(body.get("tokens") or [])})
                if self.path == "/completion":
                    return self._completion(body)
                if self.path == "/apply-template":
                    return self._json(200, {"prompt": be.render(body)[0]})
                if self.path.startswith("/v1/chat/completions"):
                    return self._chat(body)
                return self._json(404, {"error": "not found"})
            except ContextFull as ex:                     # the client must stop or shorten, not retry
                try:
                    return self._json(400, {"error": {"message": str(ex), "type": "exceed_context_size_error"}})
                except Exception:
                    return None
            except Exception as ex:                       # report, keep serving
                import traceback
                traceback.print_exc()
                try:
                    return self._json(500, {"error": {"message": f"{type(ex).__name__}: {ex}"}})
                except Exception:
                    return None

        def _completion(self, body):
            if not body.get("stream"):
                text, finish, n_in, n_out = be.complete(body)
                return self._json(200, {"content": text, "stop": True, "stop_type": "eos" if finish == "stop" else "limit",
                                        "tokens_evaluated": n_in, "tokens_predicted": n_out})
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "close")
            self.end_headers()

            def send(obj):
                self.wfile.write(b"data: " + json.dumps(obj).encode() + b"\n\n")
                self.wfile.flush()
            try:
                text, finish, n_in, n_out = be.complete(body, lambda d: send({"content": d, "stop": False}))
            except ContextFull as ex:
                send({"error": {"message": str(ex), "type": "exceed_context_size_error"}})
                return
            send({"content": "", "stop": True, "stop_type": "eos" if finish == "stop" else "limit",
                  "tokens_evaluated": n_in, "tokens_predicted": n_out})

        def _chat(self, body):
            cid, created = "chatcmpl-" + uuid.uuid4().hex[:24], int(time.time())
            base = {"id": cid, "object": "chat.completion.chunk", "created": created, "model": be.name}
            if not body.get("stream"):
                r, finish, usage, info = be.generate(body)
                return self._json(200, {"id": cid, "object": "chat.completion", "created": created, "model": be.name,
                                        "choices": [{"index": 0, "message": _msg(r), "finish_reason": finish}],
                                        "usage": usage, "x_hgrt": info})
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "close")
            self.end_headers()

            lock, last = threading.Lock(), [time.time()]

            def send(obj):
                with lock:
                    self.wfile.write(b"data: " + json.dumps(obj).encode() + b"\n\n")
                    self.wfile.flush()
                    last[0] = time.time()

            # keep-alive: a chunk with an empty delta after KEEPALIVE_S without output (prefill of a long prompt, or a
            # tool call being generated, which is held back until it is parsed): clients with a stream-idle timeout
            # (Qwen Code: 240 s) otherwise abort a request that is still running
            done = threading.Event()

            def keepalive():
                while not done.wait(KEEPALIVE_S):
                    if time.time() - last[0] >= KEEPALIVE_S:
                        try:
                            send({**base, "choices": [{"index": 0, "delta": {}}]})
                        except OSError:
                            return
            threading.Thread(target=keepalive, daemon=True).start()
            thinking = (body.get("chat_template_kwargs") or {}).get("enable_thinking", True)
            st = {"text": "", "sent_r": 0, "sent_c": 0, "in_calls": False}

            def on_text(delta):
                # stream reasoning, then content up to the first <tool_call> (held back while a prefix of it may be
                # forming); tool calls are sent whole at the end, after parsing
                st["text"] += delta
                txt = st["text"]
                if thinking:
                    i = txt.find("</think>")
                    r_end = len(txt) if i < 0 else i
                    r_safe = r_end if i >= 0 else max(0, len(txt) - len("</think>"))
                    if r_safe > st["sent_r"]:
                        send({**base, "choices": [{"index": 0, "delta": {"reasoning_content": txt[st["sent_r"]:r_safe]}}]})
                        st["sent_r"] = r_safe
                    if i < 0:
                        return
                    c0 = i + len("</think>")
                else:
                    c0 = 0
                body_txt = txt[c0:]
                if st["in_calls"]:
                    return
                j = body_txt.find(CALL_OPEN)
                if j >= 0:
                    st["in_calls"] = True
                    safe = j
                else:
                    safe = len(body_txt)
                    for k in range(1, len(CALL_OPEN)):
                        if body_txt.endswith(CALL_OPEN[:k]):
                            safe = len(body_txt) - k
                            break
                if st["sent_c"] == 0:
                    lead = len(body_txt) - len(body_txt.lstrip("\n"))
                    st["sent_c"] = min(lead, safe)
                if safe > st["sent_c"]:
                    send({**base, "choices": [{"index": 0, "delta": {"content": body_txt[st["sent_c"]:safe]}}]})
                    st["sent_c"] = safe
            send({**base, "choices": [{"index": 0, "delta": {"role": "assistant"}}]})
            try:
                r, finish, usage, info = be.generate(body, on_text)
            except Exception as ex:
                done.set()
                send({"error": {"message": f"{type(ex).__name__}: {ex}"}})
                self.wfile.write(b"data: [DONE]\n\n")
                return
            done.set()
            m = _msg(r)
            if m.get("tool_calls"):
                send({**base, "choices": [{"index": 0, "delta": {"tool_calls": [
                    {"index": k, **tc} for k, tc in enumerate(m["tool_calls"])]}}]})
            send({**base, "choices": [{"index": 0, "delta": {}, "finish_reason": finish}], "x_hgrt": info})
            if (body.get("stream_options") or {}).get("include_usage"):
                send({**base, "choices": [], "usage": usage})
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()
    return H


def main(argv=None):
    ap = argparse.ArgumentParser(prog="hgrt serve")
    ap.add_argument("--model", required=True, help="Mercurius-0.5 checkpoint directory (model.safetensors + tokenizer)")
    ap.add_argument("--name", default="mercurius-0.5-4b")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8090)
    ap.add_argument("--tmax", type=int, default=262144)
    ap.add_argument("--kv", choices=["foveakv", "exact"], default="foveakv",
                    help="foveakv (default; the checkpoint's cache, the designed read, 256K on 6 GB) or exact (~64K)")
    ap.add_argument("--glance", action="store_true", help="kv foveakv: + Glance in compute mode (the 2+2+2 read)")
    ap.add_argument("--mtp", type=int, default=3, help="MTP drafts per block (speculative, lossless for sampling); 0 = off")
    ap.add_argument("--prefill", choices=["dense4", "compressed"], default="dense4",
                    help="kv foveakv: dense4 (default; f16 flash attention over every coded token at 4 bits) or compressed")
    ap.add_argument("--mtp-kv", choices=["foveakv", "bf16"], default="foveakv",
                    help="the MTP head's KV cache: foveakv (default; zero-shot, ~0.15 GiB on the GPU at 256K) or bf16 (1 GiB)")
    ap.add_argument("--log", default=None, help="append every raw reply (JSON lines) to this file")
    ap.add_argument("--slots", type=int, default=2, help="slots reported by /props (requests share one cache)")
    a = ap.parse_args(argv)
    be = Backend(a.model, a.tmax, a.name, a.slots, a.kv, a.glance, a.mtp, a.log, a.prefill, a.mtp_kv)
    srv = ThreadingHTTPServer((a.host, a.port), make_handler(be))
    print(f"hgrt serve: {a.name} on http://{a.host}:{a.port} (kv {a.kv}{'+glance' if a.glance else ''}, Tmax {be.engine.Tmax}, MTP k {a.mtp})", file=sys.stderr, flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
