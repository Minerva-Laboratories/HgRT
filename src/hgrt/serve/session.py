"""One conversation on the Mercurius-0.5 engine (PackedMercuriusEngine): incremental prefill with prefix reuse,
rollback to a saved state, and sampled decoding. Two caches:

- kv="exact": the exact MLA cache (VRAM grows with the context; ~64K on a 6 GB GPU).
- kv="foveakv" (the checkpoint's own, the design point; 256K on a 6 GB GPU): the FoveaKV designed read with the
  compressed prefill. A prompt is prefilled in chunks; every chunk retires the complete blocks before it by decode's
  rule and reads them through the decode read, and its own rows and the block-retired tail exactly from the ring (as
  the one-shot prefill). A continuation starts its first chunk at the cache end instead of at a multiple of PF_CHUNK
  (as llama.cpp continues a cached prompt); every chunk's length is capped so the ring never overwrites a token that is
  not yet encoded or that the chunk still reads exactly.

An agent sends the whole conversation every turn. The rendered prompt of turn n + 1 usually starts with the tokens of
turn n (prompt + reply); the session keeps the tokens its cache holds and feeds only the new suffix. Where the new prompt
departs from the cache, the session goes back to the latest saved state at or before the first differing token.

The MLA cache / FoveaKV codes are positional (a rollback only moves the position; later rows are rewritten before they
are read), but the GDN-2 layers are recurrent, and with FoveaKV the exact ring and the encoder's progress also hold
recent tokens: a state holds those, on the host (states cost no VRAM). States are saved at every prompt end and every
`every` tokens inside long prefills.
"""
import torch

from ..mercurius_packed import DEV, PF_CHUNK, PackedMercuriusEngine


class Session:
    def __init__(self, engine: PackedMercuriusEngine, chunk=1024, keep_states=12, every=8192):
        self.e, self.chunk, self.keep_states, self.every = engine, chunk, keep_states, every
        self.fovea = engine.kv == "foveakv"
        if self.fovea and engine.fovea_prefill != "compressed":
            raise ValueError("Session with kv='foveakv' needs fovea_prefill='compressed'")
        if self.fovea and engine.glance is not None:
            raise ValueError("Session with kv='foveakv': the Glance read is not supported yet")
        if engine.mtp is not None:
            raise ValueError("Session: build the engine with mtp=False")
        self.tokens = []                  # the tokens whose cache / recurrent state the engine holds, in order
        self.states = {}                  # position -> saved state at that position
        self.e.reset()
        self.f_enc = 0                    # FoveaKV: tokens [0, f_enc) are encoded (codes valid)
        self.states[0] = self._snap()
        self.stats = {"prefilled": 0, "reused": 0, "rollbacks": 0}

    # ------------------------------------------------------------------------------------------------ state
    def _snap(self):
        e = self.e
        s = {"gdn": [(d["conv"].to("cpu"), d["S"].to("cpu")) for d in e.layers if d["kind"] == "gdn2"]}
        if self.fovea:
            s["ring"] = [(d["f_ring_c"].to("cpu"), d["f_ring_r"].to("cpu")) for d in e.layers if d["kind"] == "mla"]
            s["f_enc"] = self.f_enc
        return s

    def _save(self):
        p = len(self.tokens)
        if p in self.states:
            return
        self.states[p] = self._snap()
        while len(self.states) > self.keep_states:       # keep position 0 and the most recent ones
            del self.states[min(k for k in self.states if k > 0)]

    def _rollback(self, p):
        """go back to position p (a key of self.states)."""
        e, s = self.e, self.states[p]
        for d, (c, S) in zip([d for d in e.layers if d["kind"] == "gdn2"], s["gdn"]):
            d["conv"].copy_(c); d["S"].copy_(S)
        if self.fovea:
            for d, (c, r) in zip([d for d in e.layers if d["kind"] == "mla"], s["ring"]):
                d["f_ring_c"].copy_(c); d["f_ring_r"].copy_(r)
            self.f_enc = s["f_enc"]
            e.fovea_on = p > 0
        e.pos.fill_(p)
        self.tokens = self.tokens[:p]
        for k in [k for k in self.states if k > p]:
            del self.states[k]
        self.stats["rollbacks"] += 1

    # ------------------------------------------------------------------------------------------------ prompt
    @torch.no_grad()
    def _extend(self, toks):
        """prefill toks at positions len(self.tokens) ... -> logits of the last (in e.logits[0])."""
        e, n, p0 = self.e, len(toks), len(self.tokens)
        if p0 + n > e.Tmax:
            raise ValueError(f"context of {p0 + n} tokens is longer than the engine's Tmax = {e.Tmax}")
        ids = torch.tensor(toks, device=DEV)
        if self.fovea:
            blk = e.kvc["block"]
            RW = next(d for d in e.layers if d["kind"] == "mla")["f_ring_c"].shape[0]
            e.f_pfmode, e.f_enc = "compressed", self.f_enc
            e._pf_alloc(min(PF_CHUNK, n))
        else:
            e.f_pfmode = "exact"
            e._pf_alloc(min(self.chunk, n))
        pf = e.pf
        i = 0
        while i < n:
            c0 = p0 + i
            if self.fovea:
                nc = max(0, (c0 - blk) // blk * blk)
                M = min(PF_CHUNK, RW - (c0 - nc), n - i)
                e.fovea_on = False                       # prompt rows: the compressed prefill's read
            else:
                M = min(self.chunk, n - i)
            pf["toks"][:M].copy_(ids[i:i + M])
            torch.arange(c0, c0 + M, device=DEV, out=pf["pos"][:M])
            if self.fovea:
                pf["c0"], pf["enc"] = c0, e._pf_fovea_retire_range(c0)
            e._pf_rows(M)
            i += M
            self.tokens.extend(toks[i - M:i])
            if self.fovea:
                self.f_enc = e.f_enc
            if i < n and self.every and (c0 + M) // self.every > c0 // self.every:
                e.pos.fill_(c0 + M)                      # a state inside a long prefill (cheap later rollbacks)
                if self.fovea:
                    e._pf_fovea_boundary(c0 + M)
                    self.f_enc = e.f_enc
                self._save()
        e.hn[0].copy_(pf["hn"][M - 1])
        e.head(e.hn, 1, e.logits)
        e.pos.fill_(p0 + n)
        if self.fovea:                                   # as calibrate_fovea after a compressed prefill
            e._pf_fovea_boundary(p0 + n)
            self.f_enc = e.f_enc
            e.fovea_on = True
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
        if self.fovea:                     # decode row p encodes token p - window itself
            self.f_enc = max(self.f_enc, len(self.tokens) - self.e.kvc["window"])
        return lg

    @property
    def room(self):
        return self.e.Tmax - len(self.tokens)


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
