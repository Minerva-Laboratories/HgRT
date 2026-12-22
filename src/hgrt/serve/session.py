"""One conversation on the Mercurius-0.5 engine (PackedMercuriusEngine, exact KV cache): incremental prefill with prefix
reuse, rollback to a saved state, and sampled decoding.

An agent sends the whole conversation every turn. The rendered prompt of turn n + 1 usually starts with the tokens of
turn n (prompt + reply); the session keeps the tokens its cache holds and feeds only the new suffix. Where the new prompt
departs from the cache (the template re-renders a reply differently from how it was sampled, or a client edits the
history), the session goes back to the latest saved state at or before the first differing token and prefills from there.

The MLA cache is positional (a rollback only moves the position), but the GDN-2 layers are recurrent, so a rollback needs
their state at that position: the session saves it at every prompt boundary (the end of each prefill), which is where
the next turn's prompt can depart from the cache.
"""
import torch

from ..mercurius_packed import DEV, PackedMercuriusEngine


class Session:
    def __init__(self, engine: PackedMercuriusEngine, chunk=1024, keep_states=8):
        if engine.kv != "exact":
            raise ValueError("Session needs kv='exact' (incremental prefill over the exact cache)")
        self.e, self.chunk, self.keep_states = engine, chunk, keep_states
        self.tokens = []                  # the tokens whose K/V and recurrent state the engine holds, in order
        self.states = {}                  # position -> GDN-2 state at that position (saved at prompt boundaries)
        self.e.reset()
        self.states[0] = self.e._snapshot()
        self.stats = {"prefilled": 0, "reused": 0, "rollbacks": 0}

    # ------------------------------------------------------------------------------------------------ state
    def _save(self):
        p = len(self.tokens)
        self.states[p] = self.e._snapshot()
        while len(self.states) > self.keep_states:       # keep position 0 and the most recent ones
            del self.states[min(k for k in self.states if k > 0)]

    def _rollback(self, p):
        """go back to position p (a key of self.states)."""
        self.e._restore(self.states[p])
        self.e.pos.fill_(p)
        self.tokens = self.tokens[:p]
        for k in [k for k in self.states if k > p]:
            del self.states[k]
        self.stats["rollbacks"] += 1

    # ------------------------------------------------------------------------------------------------ prompt
    @torch.no_grad()
    def _extend(self, toks):
        """prefill toks at positions len(self.tokens) ... (exact cache, chunks of self.chunk) -> logits of the last."""
        e, n, p0 = self.e, len(toks), len(self.tokens)
        if p0 + n > e.Tmax:
            raise ValueError(f"context of {p0 + n} tokens is longer than the engine's Tmax = {e.Tmax}")
        e.f_pfmode = "exact"
        e._pf_alloc(min(self.chunk, n))
        pf = e.pf
        ids = torch.tensor(toks, device=DEV)
        for c0 in range(0, n, self.chunk):
            M = min(self.chunk, n - c0)
            pf["toks"][:M].copy_(ids[c0:c0 + M])
            torch.arange(p0 + c0, p0 + c0 + M, device=DEV, out=pf["pos"][:M])
            e._pf_rows(M)
        e.hn[0].copy_(pf["hn"][M - 1])
        e.head(e.hn, 1, e.logits)
        e.pos.fill_(p0 + n)
        self.tokens.extend(toks)
        self.stats["prefilled"] += n

    @torch.no_grad()
    def feed(self, prompt):
        """make the cache hold exactly `prompt` (token ids) and return the logits for the next token (fp32, (V,))."""
        if not prompt:
            raise ValueError("empty prompt")
        common = 0
        for a, b in zip(self.tokens, prompt):
            if a != b:
                break
            common += 1
        if common == len(prompt):          # the prompt is a prefix of the cache: its last token must be fed again
            common -= 1
        if common < len(self.tokens):      # departs (or ends) inside the cache: back to the latest state at or before
            back = max(k for k in self.states if k <= common)
            self._rollback(back)
            common = back
        self.stats["reused"] += common
        self._extend(prompt[common:])
        self._save()
        return self.e.logits[0]

    # ------------------------------------------------------------------------------------------------ decode
    @torch.no_grad()
    def step(self, token):
        """append one generated token -> logits for the next (fp32, (V,))."""
        if len(self.tokens) + 1 > self.e.Tmax:
            raise ValueError("context full")
        lg = self.e.step(token)
        self.tokens.append(token)
        return lg


def sample(logits, temperature=0.6, top_p=0.95, top_k=20, min_p=0.0, presence_penalty=0.0, seen=None,
           generator=None):
    """one token from fp32 logits (V,). temperature 0 -> greedy. presence_penalty is subtracted once from every token
    id in `seen` (a LongTensor of ids already generated), as llama.cpp / vLLM do."""
    lg = logits.float()
    if presence_penalty and seen is not None and len(seen):
        lg = lg.clone()
        lg[seen] -= presence_penalty
    if temperature <= 0:
        return int(torch.argmax(lg))
    if top_k and top_k > 0:
        vals, idx = torch.topk(lg, min(top_k, lg.numel()))
    else:
        vals, idx = torch.sort(lg, descending=True)
    p = torch.softmax(vals / temperature, -1)
    if min_p and min_p > 0:
        keep = p >= min_p * p[0]
        p = p * keep
    if top_p and top_p < 1:
        c = torch.cumsum(p, -1)
        keep = (c - p) < top_p * c[-1]                    # keep the smallest prefix whose mass reaches top_p
        p = p * keep
    p = p / p.sum()
    return int(idx[torch.multinomial(p, 1, generator=generator)])
