"""One conversation on the Mercurius-0.5 engine (PackedMercuriusEngine): incremental prefill with prefix reuse,
rollback to a saved state, and sampled decoding. Two caches:

- kv="exact": the exact MLA cache (VRAM grows with the context; ~64K on a 6 GB GPU).
- kv="foveakv" (the checkpoint's own, the design point; 256K on a 6 GB GPU): the FoveaKV designed read with the
  compressed prefill, optionally with Glance in compute mode (engine glance=True: the 2+2+2 read of the training
  student, unselected pages skipped; the page layout is built from the first chunk, as the one-shot prefill). A prompt is prefilled in chunks; every chunk retires the complete blocks before it by decode's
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

from ..mercurius_packed import DEV, PF_CHUNK, PackedMercuriusEngine, mtp_fovea_restore, mtp_fovea_state


class Session:
    def __init__(self, engine: PackedMercuriusEngine, chunk=1024, keep_states=12, every=8192):
        self.e, self.chunk, self.keep_states, self.every = engine, chunk, keep_states, every
        self.fovea = engine.kv == "foveakv"
        if self.fovea and engine.fovea_prefill not in ("compressed", "dense4"):
            raise ValueError("Session with kv='foveakv' needs fovea_prefill 'compressed' or 'dense4' (chunked)")
        self.glance = engine.glance is not None
        if self.glance and (not self.fovea or engine.glance["mode"] != "compute"):
            raise ValueError("Session: Glance is supported with kv='foveakv' in mode 'compute'")
        self.mtp = engine.mtp is not None            # MTP drafts: speculative decode (decode(k > 0))
        self.last_hn = None                          # normed final hidden of the last cached token (its MTP entry)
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
        if self.mtp:
            s["hn"] = None if self.last_hn is None else self.last_hn.to("cpu")
            if e.mtp.get("fkv") is not None:      # the MTP FoveaKV cache: lengths and its raw tail
                s["mtp_fkv"] = mtp_fovea_state(e.mtp["fkv"])
        if self.glance:                   # pages summarised so far; the layout (g_tmap) is fixed once clustered
            s["g"] = [(int(d["g_nsum"]), bool(d.get("g_clu", False))) for d in e.layers if d["kind"] == "mla"]
        return s

    def _glance_reset(self):
        """a prompt from position 0: no layout, no summaries (as engine.prefill)."""
        for d in self.e.layers:
            if d["kind"] == "mla":
                d.pop("g_S", None)
                d["g_clu"] = False
                d["g_nsum"].zero_()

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
        if self.glance:
            if p == 0:
                self._glance_reset()
            else:
                for d, (nsum, clu) in zip([d for d in e.layers if d["kind"] == "mla"], s["g"]):
                    d["g_nsum"].fill_(nsum)
                    if not clu:           # a state saved before the layout was built (a prompt under one chunk)
                        d.pop("g_S", None)
                        d["g_clu"] = False
        if self.mtp:
            self.last_hn = None if s["hn"] is None else s["hn"].to(DEV)
            if "mtp_fkv" in s:
                mtp_fovea_restore(e.mtp["fkv"], s["mtp_fkv"])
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
            e.f_pfmode, e.f_enc = "compressed", self.f_enc       # both chunked prefills (the layer picks dense4)
            if self.glance and p0 == 0:
                self._glance_reset()
            e._pf_alloc(min(PF_CHUNK, n))
        else:
            e.f_pfmode = "exact"
            e._pf_alloc(min(self.chunk, n))
        pf = e.pf
        if self.mtp and p0 > 0 and self.last_hn is not None:   # MTP entry of the last cached token: (h, first new token)
            e._mtp(1, self.last_hn, ids[:1], p0 - 1, fill_only=True)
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
            R = M if i + M < n else M - 1                # MTP cache entry j: (h_j, x_{j+1})
            if self.mtp and R > 0:
                e._mtp(R, pf["hn"][:R], ids[i + 1:i + 1 + R], c0, fill_only=True)
            i += M
            self.tokens.extend(toks[i - M:i])
            if self.fovea:
                self.f_enc = e.f_enc
            if i < n and self.every and (c0 + M) // self.every > c0 // self.every:
                e.pos.fill_(c0 + M)                      # a state inside a long prefill (cheap later rollbacks)
                if self.fovea:
                    self._boundary(c0 + M)
                self._save()
        e.hn[0].copy_(pf["hn"][M - 1])
        self.last_hn = e.hn[:1].clone()
        e.head(e.hn, 1, e.logits)
        e.pos.fill_(p0 + n)
        if self.fovea:                                   # as calibrate_fovea after a compressed prefill
            self._boundary(p0 + n)
            e.fovea_on = True
        self.stats["prefilled"] += n

    def _boundary(self, P):
        e = self.e
        e.f_enc = self.f_enc
        if self.glance:
            e._glance_pf_boundary(P)
        else:
            e._pf_fovea_boundary(P)
        self.f_enc = e.f_enc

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
        if self.mtp:
            self.last_hn = self.e.hn[:1].clone()
        if self.fovea:                     # decode row p encodes token p - window itself
            self.f_enc = max(self.f_enc, len(self.tokens) - self.e.kvc["window"])
        return lg

    @torch.no_grad()
    def decode(self, logits, params, max_new, stop_ids, generator=None, banned=None, k=0, on_token=None):
        """sample up to max_new tokens after feed() -> (tokens, finish "stop" | "length", stats). k > 0 (an engine with
        MTP): speculative, k MTP drafts per block, lossless for sampling: a draft d (the draft head's top token) is
        accepted with probability p(d) under the target's sampling distribution p of its row, else the row's token is
        drawn from p without d (renormalised) -- the output has the distribution of plain sampling (temperature 0:
        the greedy tokens). The stop token is not fed. banned: token ids excluded at the first position only.
        on_token(t) after each emitted token (may raise to stop)."""
        e, out, seen = self.e, [], set()
        pres = params.get("presence_penalty", 0.0)

        def dist(lg, first):
            if (first and banned is not None) or (pres and seen):
                lg = lg.float().clone()                        # never modify the engine's logits buffer
                if first and banned is not None:
                    lg[banned] = float("-inf")
                if pres and seen:
                    lg[torch.tensor(sorted(seen), device=lg.device)] -= pres
            return probs(lg, **{k_: params[k_] for k_ in ("temperature", "top_p", "top_k", "min_p")})

        def emit(t):
            out.append(t)
            if pres:
                seen.add(t)
            if on_token is not None:
                on_token(t)

        if k <= 0 or not self.mtp:
            lg = logits
            while len(out) < max_new:
                idx, p = dist(lg, not out)
                t = int(idx[torch.multinomial(p, 1, generator=generator)])
                if t in stop_ids:
                    return out, "stop", {}
                emit(t)
                if len(out) >= max_new or self.room < 1:
                    break
                lg = self.step(t)
            return out, "length", {}
        blocks = acc = drafted = 0
        idx, p = dist(logits, True)
        x = int(idx[torch.multinomial(p, 1, generator=generator)])
        if x in stop_ids:
            return out, "stop", {}
        emit(x)
        P = len(self.tokens)
        drafts = e._draft(self.last_hn, x, P - 1, k)
        while len(out) < max_new:
            drafts = drafts[:max(0, min(k, self.room - 1))]
            block = [x] + drafts
            e._run(block, slots=True)
            lgs = e.logits[:len(block)]
            a, t, stop_draft = 0, None, False
            for j, d in enumerate(drafts):
                idx, p = dist(lgs[j], False)
                hit = (idx == d).nonzero()
                pd = float(p[hit[0, 0]]) if len(hit) else 0.0
                if pd > 0 and float(torch.rand((), generator=generator, device=p.device)) < pd:
                    a += 1
                    if d in stop_ids:
                        t, stop_draft = d, True
                        break
                    emit(d)
                    if len(out) >= max_new:
                        break
                    continue
                if len(hit):
                    p = p.clone(); p[hit[0, 0]] = 0
                t = int(idx[torch.multinomial(p, 1, generator=generator)])
                break
            rows = a if stop_draft else a + 1                  # rows fed: x and the accepted drafts (not a stop)
            if t is None and len(out) < max_new:               # every draft accepted: the bonus row
                idx, p = dist(lgs[a], False)
                t = int(idx[torch.multinomial(p, 1, generator=generator)])
            blocks += 1; acc += a; drafted += len(drafts)
            for d_ in e.layers:                                # commit the state after the last fed row
                if d_["kind"] == "gdn2":
                    d_["conv"].copy_(d_["conv_slots"][rows - 1])
                    d_["S"].copy_(d_["S_slots"][rows - 1])
            hrows = e.hn[:rows].clone()
            base = len(self.tokens)
            self.tokens.extend(block[:rows])
            e.pos.fill_(len(self.tokens))
            self.last_hn = hrows[-1:].clone()
            if self.fovea:
                self.f_enc = max(self.f_enc, len(self.tokens) - e.kvc["window"])
            if t is None or len(out) >= max_new:
                break
            if t in stop_ids:
                return out, "stop", {"blocks": blocks, "accepted": acc, "drafted": drafted}
            emit(t)
            if self.room < 1:
                break
            x = t
            drafts = e._draft(hrows, x, base, k, fill_toks=block[1:rows] + [x])
        return out, "length", {"blocks": blocks, "accepted": acc, "drafted": drafted}

    @property
    def room(self):
        return self.e.Tmax - len(self.tokens)


def probs(lg, temperature=0.6, top_p=0.95, top_k=20, min_p=0.0):
    """the sampling distribution over candidate ids -> (ids, probabilities); temperature 0: the argmax alone."""
    if temperature <= 0:
        i = torch.argmax(lg)
        return i[None], torch.ones(1, device=lg.device)
    if top_k and top_k > 0:
        vals, idx = torch.topk(lg, min(top_k, lg.numel()))
    else:
        vals, idx = torch.sort(lg, descending=True)
    p = torch.softmax(vals / temperature, -1)
    if min_p and min_p > 0:
        p = p * (p >= min_p * p[0])
    if top_p and top_p < 1:
        c = torch.cumsum(p, -1)
        p = p * ((c - p) < top_p * c[-1])
    return idx, p / p.sum()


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
