"""One conversation on the Mercurius-0.5 engine (PackedMercuriusEngine): incremental prefill with prefix reuse,
rollback to a saved state, and sampled decoding. Two caches:

- kv="exact": the exact MLA cache (VRAM grows with the context; ~64K on a 6 GB GPU).
- kv="foveakv" (the checkpoint's own, the design point; 256K on a 6 GB GPU): the FoveaKV designed read with a chunked
  prefill; with Glance (engine glance=..., the server's default: Glance page selection over the checkpoint's FoveaKV
  code -- 2+2 CB4 for Mercurius-0.5, 2+2+2 CB6 as option code="cb6" / --kv-depth 2+2+2 -- unselected pages skipped,
  compute or memory mode; the page layout is built from the first chunk, as the one-shot prefill) the
  "compressed" prefill reads every chunk through Glance, "dense4" reads the Glance codes densely at 4 bits. A prompt is prefilled in chunks; every chunk retires the complete blocks before it by decode's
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
`every` tokens inside long prefills. A prompt-end state also holds the prompt's next-token logits, so a prompt the
cache already holds (a retried request) costs no prefill (HGRT_SESSION_LOGITS, default 1).

Branches (HGRT_SESSION_BRANCH_MB, host MiB, default 0 = off; e.g. 1536): a rollback rewrites the cache rows from the
state's encoder position on, so the abandoned branch (its tokens, its states past the rollback point and a host copy
of its token- / block-indexed cache rows from that position (states: the latest HGRT_SESSION_BRANCH_STATES = 2): FoveaKV codes, refinement planes, gains, 1 / rms, block
means, the MTP cache's codes) is kept, least recently used first out of the budget. A later prompt that matches the
abandoned branch further than the live cache resumes there: the rows are copied back and the branch's state
restored -- the engine state is exactly the one the branch had, so outputs are those of that branch. Restoring
needs the rows below the branch's start to be the same writes as when it was abandoned (generation ids per row
range). Use: a prompt that flips between two renderings of the same conversation (e.g. the Qwen3.5 template drops
the reasoning of the turns before a new user query and keeps it once the query is gone).

Live state retention (HGRT_SESSION_EVICT): "spread" (default) drops, over keep_states, the state with the closest
neighbours (never position 0 or the two latest), so early states (the first prompt's) stay; "recent" drops the oldest.
"""
import os

import numpy as np
import torch

from ..mercurius_packed import (DEV, GLANCE_EXACT_UNTIL, PF_CHUNK, PackedMercuriusEngine, mtp_fovea_restore,
                               mtp_fovea_state)
from ..spec_policy import now


LOGITS = os.environ.get("HGRT_SESSION_LOGITS", "1") != "0"
BRANCH_MB = float(os.environ.get("HGRT_SESSION_BRANCH_MB", "0"))
EVICT = os.environ.get("HGRT_SESSION_EVICT", "spread")
PLD = int(os.environ.get("HGRT_PLD", "7"))           # prompt-lookup drafts: at most this many per block (0 = off; default 7, user 2026-12-24: +9-10 % decode at 57-64K for +24 MiB VRAM)
PLD_N = int(os.environ.get("HGRT_PLD_N", "3"))       # n-gram length of the lookup key
PLD_PRIOR = float(os.environ.get("HGRT_PLD_PRIOR", "0.8"))   # prior acceptance of a lookup draft (weight 2 blocks)


class PromptLookup:
    """Prompt-lookup drafts (n-gram from the context): the continuation of the latest earlier occurrence of the last
    PLD_N tokens. Drafts only: verification is unchanged (lossless as the MTP drafts: a deterministic draft d is accepted
    with probability p(d)). The chance that draft j is accepted given drafts 1 .. j - 1 were is learned online per
    position and match-length bin (prior HGRT_PLD_PRIOR = 0.8, weight 2); a block uses n lookup drafts when the expected tokens per second
    (1 + sum_j prod c, over V(n + 1, T)) beat the MTP policy's running rate, else the MTP drafts."""
    BINS = (3, 4, 8, 16)

    def __init__(self, kmax, n=PLD_N):
        self.kmax, self.n = kmax, n
        self.idx, self.upto = {}, 0
        self.a = [[PLD_PRIOR * 2.0] * len(self.BINS) for _ in range(kmax)]   # prior: acceptance PLD_PRIOR, weight 2
        self.c = [[2.0] * len(self.BINS) for _ in range(kmax)]
        self.blocks = self.accepted = self.drafted = 0

    def truncate(self, p):
        """the context changes from position p on (rollback): re-index from there"""
        self.upto = min(self.upto, p)

    def sync(self, toks):
        """index the n-grams of toks (keys ending before the last token; stale entries are checked at lookup)"""
        n, idx = self.n, self.idx
        self.upto = min(self.upto, len(toks))
        for p in range(max(self.upto, n), len(toks)):
            idx[tuple(toks[p - n:p])] = p
        self.upto = len(toks)

    def propose(self, toks, x, kmax):
        """-> (chain of up to kmax tokens, match-length bin) or ([], 0) for the context toks + [x]"""
        n = self.n
        if kmax <= 0 or len(toks) + 1 < n + 1:
            return [], 0
        self.sync(toks)
        key = tuple(toks[len(toks) - n + 1:]) + (x,)
        q = self.idx.get(key)
        if q is None or q >= len(toks) or tuple(toks[q - n:q]) != key:
            return [], 0
        L, T = n, len(toks)                                   # match length (backwards from the key), capped at 16
        while L < 16 and q - L - 1 >= 0 and toks[q - L - 1] == toks[T - L]:
            L += 1
        b = max(i for i, lo in enumerate(self.BINS) if L >= lo)
        return toks[q:q + kmax], b

    def choose(self, m, b, T, vcost, rate, fill=0.0):
        """drafts to verify out of a chain of m (0: use MTP); fill: seconds of the MTP cache fill a lookup block pays"""
        best, nb, E, S = 0.0, 0, 1.0, 1.0
        for j in range(min(m, self.kmax)):
            S *= self.a[j][b] / self.c[j][b]
            E += S
            r = E / (vcost(j + 2, T) + fill)
            if r > best:
                best, nb = r, j + 1
        return nb if rate is None or best > rate else 0

    def end(self, n, nacc, b):
        for j in range(min(n, nacc + 1)):
            self.c[j][b] += 1
            self.a[j][b] += j < nacc
        self.blocks += 1; self.accepted += min(n, nacc); self.drafted += n


REC_STATES = int(os.environ.get("HGRT_SESSION_BRANCH_STATES", "2"))   # states kept per branch record (the latest)


def _lcp(a, b):
    """length of the common prefix of two int64 numpy arrays"""
    n = min(len(a), len(b))
    if n == 0:
        return 0
    ne = np.flatnonzero(a[:n] != b[:n])
    return int(ne[0]) if ne.size else n


def _nbytes(x):
    if isinstance(x, torch.Tensor):
        return x.numel() * x.element_size()
    if isinstance(x, dict):
        return sum(_nbytes(v) for v in x.values())
    if isinstance(x, (list, tuple)):
        return sum(_nbytes(v) for v in x)
    return 0


class Session:
    def __init__(self, engine: PackedMercuriusEngine, chunk=1024, keep_states=12, every=8192, branch_mb=None,
                 evict=None, replay_prefill=None):
        self.e, self.chunk, self.keep_states, self.every = engine, chunk, keep_states, every
        self.branch_mb = BRANCH_MB if branch_mb is None else branch_mb
        self.evict = EVICT if evict is None else evict
        self.fovea = engine.kv == "foveakv"
        if replay_prefill is None:
            replay_prefill = os.environ.get("HGRT_SESSION_REPLAY_PREFILL", "0") == "1"
        self.replay_prefill = self.fovea and replay_prefill
        if self.fovea and engine.fovea_prefill not in ("compressed", "dense4"):
            raise ValueError("Session with kv='foveakv' needs fovea_prefill 'compressed' or 'dense4' (chunked)")
        self.glance = engine.glance is not None
        if self.glance and not self.fovea:
            raise ValueError("Session: Glance is supported with kv='foveakv'")
        self.g_mem = self.glance and engine.glance["mode"] == "memory"
        self.mtp = engine.mtp is not None            # MTP drafts: speculative decode (decode(k > 0))
        kp = min(PLD, max(getattr(engine, "_capture_ks", (0,))))
        self.pld = PromptLookup(kp) if self.mtp and kp > 0 else None
        self.last_hn = None                          # normed final hidden of the last cached token (its MTP entry)
        self.mtp_pend = None                         # (base, hidden rows, tokens after all but the last) of the last
        #                                              verified block: its MTP entries, written by the next draft or feed
        self.tokens = []                  # the tokens whose cache / recurrent state the engine holds, in order
        self.states = {}                  # position -> saved state at that position
        self.e.reset()
        self.f_enc = 0                    # FoveaKV: tokens [0, f_enc) are encoded (codes valid)
        self.states[0] = self._snap()
        self.stats = {"prefilled": 0, "reused": 0, "rollbacks": 0, "logit_hits": 0, "branch_hits": 0}
        # branches: generation ids of the cache rows ([(first row, id)], ascending) and the abandoned branches
        self.gen, self._gid = [(0, 0)], 0
        self.branches = []
        if self.glance or getattr(engine, "x_off", False):
            self.branch_mb = 0            # Glance page state / exact_offload host cache: not covered by the row copy
        self._rows = self._row_tensors() if self.branch_mb > 0 else []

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
            if self.g_mem:
                # Reading g_nsum above completed this stream's writes. A pinned source needs its own copy too.
                s["g_fill"] = [tuple(d[k].to("cpu", copy=True) for k in ("g_cc", "g_rc", "f_gc", "f_gr"))
                               for d in e.layers if d["kind"] == "mla"]
        return s

    def _row_tensors(self):
        """the engine's token- / block-indexed cache buffers: (tensor, dim, rows per index)"""
        e, out = self.e, []
        nb = -(-e.Tmax // 128)
        for d in e.layers:
            if d["kind"] != "mla":
                continue
            for k in ("kr", "c", "ir", "f_cc", "f_cr", "f_ccr", "f_crr", "f_gc", "f_gr", "f_ir"):
                t = d.get(k)
                if isinstance(t, torch.Tensor) and t.dim() and t.shape[0] >= e.Tmax:
                    out.append((t, 0, 1))
            for k in ("f_Mc", "f_Mr"):
                t = d.get(k)
                if isinstance(t, torch.Tensor) and t.dim() and t.shape[0] >= nb:
                    out.append((t, 0, 128))
        if self.mtp:
            c = e.mtp.get("fkv")
            if c is not None and getattr(c, "win", 0):
                pass                      # windowed MTP cache: rows move (off / gen); a restore checks them instead
            elif c is not None:
                for k in ("khi", "vhi", "klo", "vlo", "kg16", "vg16", "kg8", "vg8"):
                    t = getattr(c, k, None)
                    if isinstance(t, torch.Tensor) and t.dim() >= 2 and t.shape[1] >= c.cap:
                        out.append((t, 1, 1))
                for k in ("kmu", "vmu"):
                    t = getattr(c, k, None)
                    if isinstance(t, torch.Tensor) and t.dim() >= 2 and t.shape[1] >= c.cap // 128:
                        out.append((t, 1, 128))
            else:
                out += [(e.mtp[k], 0, 1) for k in ("K", "Vc") if k in e.mtp]
        return out

    def _rows_lo(self, p):
        """the first cache row a rollback to state p may rewrite (block-aligned): its encoder positions"""
        s = self.states[p]
        lo = min(p, s.get("f_enc", p))
        if "mtp_fkv" in s and not s["mtp_fkv"].get("off", 0) and not getattr(self.e.mtp["fkv"], "win", 0):
            lo = min(lo, s["mtp_fkv"]["n_comp"])
        return lo // 128 * 128

    def _rows_save(self, lo, hi):
        out = []
        for t, dim, u in self._rows:
            a, b = lo // u, min(t.shape[dim], -(-hi // u))
            out.append(t.narrow(dim, a, max(0, b - a)).to("cpu", copy=True) if b > a else None)
        return out

    def _rows_load(self, lo, rows):
        for (t, dim, u), x in zip(self._rows, rows):
            if x is not None:
                t.narrow(dim, lo // u, x.shape[dim]).copy_(x)

    def _new_gen(self, lo):
        self._gid += 1
        self.gen = [g for g in self.gen if g[0] < lo] + [(lo, self._gid)]

    def _abandon(self, lo, keep_le):
        """keep the live branch beyond row lo as a branch record (states past keep_le move into it)"""
        moved = {k: v for k, v in self.states.items() if k > keep_le}
        for k in moved:
            del self.states[k]
        if self.branch_mb <= 0 or not moved or len(self.tokens) <= lo:
            return
        moved = {k: moved[k] for k in sorted(moved)[-REC_STATES:]}   # the branch's latest states
        rec = {"ta": np.asarray(self.tokens, dtype=np.int64), "gen": list(self.gen), "lo": lo,
               "rows": self._rows_save(lo, len(self.tokens)), "states": moved}
        rec["bytes"] = _nbytes(rec["rows"]) + _nbytes(list(moved.values())) + rec["ta"].nbytes
        self.branches.append(rec)
        budget = self.branch_mb * 2 ** 20
        while self.branches and sum(r["bytes"] for r in self.branches) > budget:
            self.branches.pop(0)                         # least recently used first

    def _compat(self, rec):
        """rec's rows below its start are the live cache's (the same writes)"""
        lo = rec["lo"]
        return [g for g in self.gen if g[0] < lo] == [g for g in rec["gen"] if g[0] < lo]

    def _glance_reset(self):
        """a prompt from position 0: no layout, no summaries (as engine.prefill)."""
        for d in self.e.layers:
            if d["kind"] == "mla":
                d.pop("g_S", None)
                d["g_clu"] = False
                d["g_nsum"].zero_()
        self.e.g_t1 = None

    def _save(self, logits=None):
        p = len(self.tokens)
        if p in self.states:
            if logits is not None and "logits" not in self.states[p]:
                self.states[p]["logits"] = logits.to("cpu", copy=True)
            return
        self.states[p] = self._snap()
        if logits is not None:
            self.states[p]["logits"] = logits.to("cpu", copy=True)
        while len(self.states) > self.keep_states:
            ks = sorted(self.states)
            if self.evict == "recent" or len(ks) < 4:    # keep position 0 and the most recent ones
                del self.states[ks[1]]
                continue
            # spread: drop the state whose neighbours are closest (never 0 or the two latest)
            j = min(range(1, len(ks) - 2), key=lambda i: ks[i + 1] - ks[i - 1])
            del self.states[ks[j]]

    def _rollback(self, p):
        """go back to position p (a key of self.states). Branches: the part past p is kept as a branch record."""
        if len(self.tokens) > p:
            lo = self._rows_lo(p)
            self._abandon(lo, p)
            self._new_gen(lo)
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
            if self.g_mem:
                # The last encode may still be writing the mapped buffer that this rollback replaces.
                if p and e.glance.get("fill") == "host":
                    torch.cuda.current_stream().synchronize()
                for i, d in enumerate([d for d in e.layers if d["kind"] == "mla"]):
                    if p > 0:
                        for k, v in zip(("g_cc", "g_rc", "f_gc", "f_gr"), s["g_fill"][i]):
                            d[k].copy_(v)
                    e._glance_reset_cache(d)
        if self.mtp:
            self.last_hn = None if s["hn"] is None else s["hn"].to(DEV)
            self.mtp_pend = None
            if "mtp_fkv" in s:
                mtp_fovea_restore(e.mtp["fkv"], s["mtp_fkv"])
        e.pos.fill_(p)
        if hasattr(e, "fovea_cache_inval"):
            e.fovea_cache_inval(p)        # fovea_cache: rows from p on will be rewritten
        self.tokens = self.tokens[:p]
        if self.pld is not None:
            self.pld.truncate(p)
        for k in [k for k in self.states if k > p]:
            del self.states[k]
        self.stats["rollbacks"] += 1

    def _switch(self, rec):
        """make branch record rec the live cache (rows copied back, its tokens and states); the live part past rec's
        start becomes a record itself. The caller then rolls back to one of rec's states."""
        self.branches.remove(rec)
        lo = rec["lo"]
        self._abandon(lo, lo)
        self._rows_load(lo, rec["rows"])
        self.e.fovea_cache_inval(lo) if hasattr(self.e, "fovea_cache_inval") else None
        self.tokens = rec["ta"].tolist()
        if self.pld is not None:
            self.pld.truncate(lo)
        self.states.update(rec["states"])
        self.gen = list(rec["gen"])
        self.stats["branch_hits"] += 1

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
            e.f_pfmode, e.f_enc = "compressed", self.f_enc       # both chunked prefills: the MLA layer reads the
            #                                                       chunk by fovea_prefill (dense4) or through Glance
            if self.glance and p0 == 0:
                self._glance_reset()
            e._pf_alloc(min(PF_CHUNK, n))
        else:
            e.f_pfmode = "exact"
            e._pf_alloc(min(self.chunk, n))
        pf = e.pf
        pend, self.mtp_pend = self.mtp_pend, None
        if self.mtp and pend is not None and pend[0] + pend[1].shape[0] == p0:
            # the last decode block's rows (a reply's end): their entries (h_i, x_{i+1}), as the next draft would write
            e._mtp(pend[1].shape[0], pend[1], torch.tensor(pend[2] + toks[:1], device=DEV), pend[0], fill_only=True)
        elif self.mtp and p0 > 0 and self.last_hn is not None:   # MTP entry of the last cached token: (h, first new token)
            e._mtp(1, self.last_hn, ids[:1], p0 - 1, fill_only=True)
        i = 0
        while i < n:
            c0 = p0 + i
            if self.fovea:
                nc = max(0, (c0 - blk) // blk * blk)
                M = min(PF_CHUNK, RW - (c0 - nc), n - i)
                if self.glance and e._g_split() and c0 < GLANCE_EXACT_UNTIL:
                    M = min(M, GLANCE_EXACT_UNTIL - c0)  # rows below the split read exactly: chunks end at it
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
            # Keep the last complete prefill chunk before a partial tail. A later
            # extension can rebuild that tail with the one-shot chunk boundaries.
            anchor = (self.replay_prefill and not self.mtp and
                      0 < n - i < PF_CHUNK and (p0 + i) % PF_CHUNK == 0)
            periodic = i < n and self.every and (c0 + M) // self.every > c0 // self.every
            # An interior MTP entry already contains the next token. Replay
            # may replace it, so only reuse completed prompt states with MTP.
            if anchor or (periodic and not (self.replay_prefill and self.mtp)):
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
        P = len(prompt)
        pa = np.asarray(prompt, dtype=np.int64)
        common = _lcp(np.asarray(self.tokens, dtype=np.int64), pa)

        def usable(states, m):              # the latest state usable for this prompt within its first m tokens
            ks = [k for k, v in states.items() if k <= m and
                  ((k < P and (not self.replay_prefill or k % PF_CHUNK == 0))
                   or (k == P and LOGITS and "logits" in v))]
            return max(ks) if ks else None
        # Decode can end on an aligned position too. Only saved prefill
        # states establish that a prefix followed the prefill schedule.
        append = not self.replay_prefill and common == len(self.tokens) and common < P
        best, rec = (common if append else usable(self.states, common)), None
        for r in self.branches:
            if r["ta"].shape[0] > best and self._compat(r):
                s_ = usable(r["states"], _lcp(r["ta"], pa))
                if s_ is not None and s_ > best:
                    best, rec = s_, r
        if rec is not None:
            self._switch(rec)
            self._rollback(best)
        elif best < len(self.tokens) or (best == P and P == len(self.tokens)):
            self._rollback(best)
        self.stats["reused"] += best
        if best == P:                      # the whole prompt: its saved logits (no prefill)
            self.e.logits[0].copy_(self.states[P]["logits"])
            self.stats["logit_hits"] += 1
            return self.e.logits[0]
        self._extend(prompt[best:])
        self._save(self.e.logits[0] if LOGITS else None)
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
        if self.fovea and not (self.glance and self.e._g_deferred()):   # decode row p encodes token p - window
            self.f_enc = max(self.f_enc, len(self.tokens) - self.e.kvc["window"])
        return lg

    def decode(self, *args, **kw):
        """_decode, then the engine's page-cache check (memory mode)."""
        out = self._decode(*args, **kw)
        if self.glance:
            self.e.glance_check()
        return out

    @torch.no_grad()
    def _decode(self, logits, params, max_new, stop_ids, generator=None, banned=None, k=0, on_token=None, stop_check=None):
        """sample up to max_new tokens after feed() -> (tokens, finish "stop" | "length", stats). k > 0 (an engine with
        MTP): speculative, k MTP drafts per block; k="auto": the depth of every block chosen by the engine's
        spec_policy.DepthPolicy (0 .. the largest captured k; capture(ks) with a k > 0), as engine.generate(k="auto").
        Lossless for sampling: a draft d (the draft head's top token) is accepted with probability p(d) under the
        target's sampling distribution p of its row, else the row's token is drawn from p without d (renormalised) --
        the output has the distribution of plain sampling (temperature 0: the greedy tokens). The acceptance of a block
        is computed on the GPU for all its rows at once (one host sync per block). The stop token is not fed. banned:
        token ids excluded at the first position only. on_token(t) after each emitted token (may raise to stop).
        stop_check() -> True ends the reply as "length" at a consistent point (after a token / a committed block)."""
        e, out, seen = self.e, [], set()
        pres = params.get("presence_penalty", 0.0)
        sp = {k_: params[k_] for k_ in ("temperature", "top_p", "top_k", "min_p")}

        def dist(lg, first):
            if (first and banned is not None) or (pres and seen):
                lg = lg.float().clone()                        # never modify the engine's logits buffer
                if first and banned is not None:
                    lg[banned] = float("-inf")
                if pres and seen:
                    lg[torch.tensor(sorted(seen), device=lg.device)] -= pres
            return probs(lg, **sp)

        def emit(t):
            out.append(t)
            if pres:
                seen.add(t)
            if on_token is not None:
                on_token(t)

        pol = None
        if k == "auto":
            pol = getattr(e, "_policy", None) if self.mtp else None
            if pol is None:
                k = 0
            else:
                pol.rate = None                                # the rate depends on the context: per call
                hist0 = list(pol.hist)
        if pol is None and (k <= 0 or not self.mtp):
            lg = logits
            while len(out) < max_new:
                idx, p = dist(lg, not out)
                t = int(idx[torch.multinomial(p, 1, generator=generator)])
                if t in stop_ids:
                    return out, "stop", {}
                emit(t)
                if len(out) >= max_new or self.room < 1 or (stop_check is not None and stop_check()):
                    break
                lg = self.step(t)
            return out, "length", {}
        blocks = acc = drafted = 0
        pl_b = pl_a = pl_d = 0                                 # prompt-lookup blocks / accepted / drafted
        st = {}
        idx, p = dist(logits, True)
        x = int(idx[torch.multinomial(p, 1, generator=generator)])
        if x in stop_ids:
            return out, "stop", st
        emit(x)
        hrows, base, fill = self.last_hn, len(self.tokens) - 1, None
        finish = "length"
        while len(out) < max_new:
            npl = 0
            if pol is not None:                                # the policy's depth (it may verify 0 drafts: a plain step)
                pol.begin(len(self.tokens))
                if self.pld is not None:                       # prompt-lookup drafts when they promise more
                    chain, pb = self.pld.propose(self.tokens, x, min(self.pld.kmax, max(0, self.room - 1)))
                    if chain:
                        npl = self.pld.choose(len(chain), pb, len(self.tokens), pol.vcost, pol.r, pol.dstep or 0.0)
                if npl:
                    td0 = now()                                # the MTP entries of the rows just fed (as a draft would)
                    nxt = fill if fill is not None else [x]
                    e._mtp(hrows.shape[0], hrows, torch.tensor(nxt, device=DEV), base, fill_only=True)
                    drafts, dprobs, nd, td = chain[:npl], [], 0, now() - td0
                else:
                    drafts, dprobs, nd, td = e._draft_auto(hrows, x, base, pol, fill)
                if len(drafts) > max(0, self.room - 1):
                    drafts, dprobs = drafts[:max(0, self.room - 1)], dprobs[:max(0, self.room - 1)]
            else:
                drafts = e._draft(hrows, x, base, k, fill_toks=fill)[:max(0, min(k, self.room - 1))]
            block = [x] + drafts
            t0 = now()
            e._run(block, slots=bool(drafts))
            if self.glance:
                e.glance_check()  # no callback may see a token from an overflowed speculative block
            acc_v, t_res, t_bonus = self._accept(e.logits[:len(block)], drafts, seen, pres, sp, generator)
            tv = now() - t0
            a, t, stop_draft = 0, None, False                  # the sequential rule over the precomputed outcomes
            for j, d in enumerate(drafts):
                if acc_v[j]:
                    a += 1
                    if d in stop_ids:
                        t, stop_draft = d, True
                        break
                    emit(d)
                    if len(out) >= max_new:
                        break
                    continue
                t = t_res[j]
                break
            nacc = 0                                           # drafts verification accepted (the policy's outcome)
            while nacc < len(drafts) and acc_v[nacc]:
                nacc += 1
            if npl:
                self.pld.end(len(drafts), nacc, pb)
                pl_b += 1; pl_a += nacc; pl_d += len(drafts)
            elif pol is not None:
                pol.end(len(drafts), nacc, dprobs, td + tv, td, nd)
            rows = a if stop_draft else a + 1                  # rows fed: x and the accepted drafts (not a stop)
            if t is None and len(out) < max_new:               # every draft accepted: the bonus row
                t = t_bonus
            blocks += 1; acc += a; drafted += len(drafts)
            if drafts:
                e.gdn_commit_rows(rows)                        # commit the state after the last fed row
            hrows = e.hn[:rows].clone()
            base = len(self.tokens)
            self.tokens.extend(block[:rows])
            e.pos.fill_(len(self.tokens))
            self.last_hn = hrows[-1:].clone()
            self.mtp_pend = (base, hrows, block[1:rows])
            if self.fovea and not (self.glance and e._g_deferred()):
                self.f_enc = max(self.f_enc, len(self.tokens) - e.kvc["window"])
            if t is None or len(out) >= max_new:
                break
            if t in stop_ids:
                finish = "stop"
                break
            emit(t)
            if self.room < 1 or (stop_check is not None and stop_check()):
                break
            x, fill = t, block[1:rows] + [t]
        st = {"blocks": blocks, "accepted": acc, "drafted": drafted}
        if self.pld is not None:
            st["pld"] = [pl_b, pl_a, pl_d]
        if pol is not None:
            st["depths"] = [a_ - b_ for a_, b_ in zip(pol.hist, hist0)]
        return out, finish, st

    def _accept(self, lgs, drafts, seen, pres, sp, generator):
        """the verification outcomes of one block, on the GPU, one host sync: for row j < len(drafts), accept draft j
        (u_j < p_j(d_j)) and the token drawn from p_j without d_j (used at the first rejection); the bonus token drawn
        from the last row's p. Row j's p carries the presence penalty of the tokens emitted before it (seen and the
        drafts before j). -> (accept flags, residual tokens, bonus token) as Python lists / int."""
        n = len(drafts)
        R = n + 1
        greedy = sp["temperature"] <= 0
        if pres and (seen or n):
            lg = lgs[:R].float().clone()                       # never modify the engine's logits buffer
            if seen:
                lg[:, torch.tensor(sorted(seen), device=lg.device)] -= pres
            for j in range(1, R):                              # row j: drafts 0 .. j - 1 emitted before it
                new = sorted({d for d in drafts[:j] if d not in seen})
                if new:
                    lg[j, torch.tensor(new, device=lg.device)] -= pres
        else:
            lg = lgs[:R]
        idx, p = probs_rows(lg, **sp)                          # (R, K) candidate ids, probabilities
        if n == 0:
            b = idx[0, 0] if greedy else idx[0, torch.multinomial(p[0], 1, generator=generator)[0]]
            return [], [], int(b)
        dv = torch.tensor(drafts, device=idx.device)
        hit = idx[:n] == dv[:, None]
        pd = (p[:n] * hit).sum(-1)
        if greedy:                                             # p is the argmax alone: accept iff the draft is it
            acc_t = hit[:, 0]
            res = idx[:n, 0]
            bon = idx[n, 0]
        else:
            u = torch.rand(n, generator=generator, device=p.device)
            acc_t = (pd > 0) & (u < pd)
            q = p[:n] * ~hit
            q = torch.where(q.sum(-1, keepdim=True) > 0, q, p[:n])   # pd = 1: always accepted, the draw is unused
            res = idx[:n].gather(1, torch.multinomial(q, 1, generator=generator))[:, 0]
            bon = idx[n, torch.multinomial(p[n], 1, generator=generator)[0]]
        v = torch.cat([acc_t.long(), res.long(), bon.long().view(1)]).tolist()
        return [bool(x) for x in v[:n]], v[n:2 * n], v[2 * n]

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


def probs_rows(lg, temperature=0.6, top_p=0.95, top_k=20, min_p=0.0):
    """probs() for every row of lg (R, V) at once -> (ids (R, K), probabilities (R, K))."""
    if temperature <= 0:
        i = torch.argmax(lg, -1, keepdim=True)
        return i, torch.ones(i.shape, device=lg.device)
    if top_k and top_k > 0:
        vals, idx = torch.topk(lg, min(top_k, lg.shape[-1]), dim=-1)
    else:
        vals, idx = torch.sort(lg, dim=-1, descending=True)
    p = torch.softmax(vals / temperature, -1)
    if min_p and min_p > 0:
        p = p * (p >= min_p * p[:, :1])
    if top_p and top_p < 1:
        c = torch.cumsum(p, -1)
        p = p * ((c - p) < top_p * c[:, -1:])
    return idx, p / p.sum(-1, keepdim=True)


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
