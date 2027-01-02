"""OpenAI-compatible chat server for Mercurius-0.5 on Apple Silicon (hgrt.metal; one engine, one conversation at a time).

    python -m hgrt.serve.metal --model /path/to/Mercurius-0.5-4B-Preview --port 8090

The endpoints, the template, the tool calls and the sampling presets are those of hgrt.serve.server. The prompt reuse, the
sampling and the verification of the drafts are those of hgrt.serve.session, with the logits on the CPU.
"""
import argparse
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from http.server import ThreadingHTTPServer

import mlx.core as mx
import numpy as np
import torch

from ..metal import MetalEngine
from .server import Backend, make_handler
from .session import Session


class _Calls:
    """the engine calls of Session: Tmax, logits (torch, CPU), step, and for a speculative block _draft, _run,
    gdn_commit_rows and pos.fill_. MetalEngine keeps the hidden rows, so hn has the rows of a block but no content."""

    def __init__(self, m):
        self.m, self.Tmax, self.pos, self.hn = m, m.Tmax, self, torch.empty(1, 0)

    def read(self, logits):
        self.logits = torch.from_numpy(np.array(logits.astype(mx.float32)))

    def step(self, token):
        self.read(self.m.step(mx.array([token])))
        return self.logits[0]

    def _draft(self, hrows, x, base, k, fill_toks=None):
        m, h, t, out = self.m, self.m.h, mx.array(fill_toks or [x]), []
        for _ in range(min(k, m.Tmax - m.pos)):
            h = m._mtp(h, t, base)[-1:]
            base += len(t)
            t = mx.argmax(m.mtp["head"](h), -1)
            out.append(t)
        return mx.concatenate(out).tolist() if out else []

    def _run(self, block, slots=True):
        self.m.h, self.hn = self.m._forward(mx.array(block)), torch.empty(len(block), 0)
        self.read(self.m.emb(self.m.h))

    def gdn_commit_rows(self, rows):
        self.m._rewind(rows)
        self.m.h = self.m.h[:rows]

    def fill_(self, n):
        assert n == self.m.pos, (n, self.m.pos)


class MetalSession(Session):
    def __init__(self, m, turn=None, keep_states=6, every=8192):
        """turn: the id of <|im_start|>. The template changes the text after the last one in the next prompt (it drops the
        reasoning), so a state is also saved there."""
        self.turn, self.e, self.keep_states, self.every, self.evict = turn, _Calls(m), keep_states, every, "spread"
        self.mtp, self.fovea, self.glance = m.mtp is not None, False, False          # MetalEngine retires the blocks itself
        self.pld, self.last_hn, self.branches, self.tokens = None, None, [], []
        self.stats = {"prefilled": 0, "reused": 0, "rollbacks": 0, "logit_hits": 0, "branch_hits": 0}
        m.reset()
        self.states = {0: self._snap()}

    def _snap(self):
        return {"state": self.e.m.snapshot()}

    def _rollback(self, p):
        self.e.m.restore(self.states[p]["state"])
        self.tokens, self.states = self.tokens[:p], {k: v for k, v in self.states.items() if k <= p}
        self.stats["rollbacks"] += 1

    def _extend(self, toks):
        m, ids, p0 = self.e.m, self.tokens + list(toks), len(self.tokens)
        if len(ids) > m.Tmax:
            raise ValueError(f"context of {len(ids)} tokens is longer than the engine's Tmax = {m.Tmax}")
        last = max((i for i in range(p0 + 1, len(ids)) if ids[i] == self.turn), default=0)
        while len(self.tokens) < len(ids):                           # states inside a long prompt, for later rollbacks
            part = (len(self.tokens) // self.every + 1) * self.every
            part = min(part, last) if len(self.tokens) < last else part
            if m.kv == "foveakv" and m.prompt == "exact":            # an exact prompt is coded after its last token
                part = len(ids)
            logits = m.prefill(ids[:part], mtp=self.mtp)
            self.tokens = ids[:part]
            if part < len(ids):
                self._save()
        self.e.read(logits)
        self.stats["prefilled"] += len(ids) - p0

    def _consistent(self, f, *args, **kw):
        """an exception (such as a client that closes the connection) can stop f inside a block: go back to a saved state."""
        try:
            return f(*args, **kw)
        except BaseException:
            self._rollback(max(self.states))
            raise

    def feed(self, prompt):
        return self._consistent(super().feed, prompt)

    def decode(self, *args, **kw):
        return self._consistent(super().decode, *args, **kw)


class MetalBackend(Backend):
    device = "cpu"

    def __init__(self, model, name="mercurius-0.5-4b", k=2, log=None, **engine):
        from transformers import AutoTokenizer
        self.log, self.slots, self.name, self.k, self.lock = log, 1, name, k, threading.Lock()
        self.tok = AutoTokenizer.from_pretrained(model)
        self.stop_ids = set(self.tok.convert_tokens_to_ids(["<|im_end|>", "<|endoftext|>"]))
        self.worker = ThreadPoolExecutor(1)                          # MLX evaluates an array on the thread that made it
        self.session = self.worker.submit(lambda: MetalSession(
            MetalEngine(model, **engine), self.tok.convert_tokens_to_ids("<|im_start|>"))).result()
        self.engine = self.session.e

    def run(self, *args, **kw):
        return self.worker.submit(super().run, *args, **kw).result()


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m hgrt.serve.metal")
    ap.add_argument("--model", required=True, help="Mercurius-0.5 checkpoint directory (model.safetensors + tokenizer)")
    ap.add_argument("--name", default="mercurius-0.5-4b")
    ap.add_argument("--host", default="127.0.0.1", help="the server has no authentication: keep it on this machine")
    ap.add_argument("--port", type=int, default=8090)
    ap.add_argument("--tmax", type=int, default=32768, help="context length; its memory is allocated at the start")
    ap.add_argument("--kv", choices=["foveakv", "exact"], default="foveakv")
    ap.add_argument("--glance", action=argparse.BooleanOptionalAction, default=None, help="page selection (default with foveakv)")
    ap.add_argument("--mtp", type=int, choices=range(4), default=2, help="MTP drafts per block, 0 = off")
    ap.add_argument("--log", default=None, help="append every raw reply (JSON lines) to this file")
    a = ap.parse_args(argv)
    be = MetalBackend(a.model, a.name, a.mtp, a.log, Tmax=a.tmax, kv=a.kv, glance=a.glance)
    srv = ThreadingHTTPServer((a.host, a.port), make_handler(be))
    print(f"hgrt serve (metal): {a.name} on http://{a.host}:{a.port}, context {a.tmax}", file=sys.stderr, flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
