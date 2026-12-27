"""Teacher targets on disk: a streaming writer (one fixed-size record per token, appended chunk by chunk), a reader,
and StoredTeacher, an object with Mercurius-Pipeline's teacher interface (src/mercurius/teachers.py: name, weight,
head (V, d_t), hidden(ids) -> final-norm hidden states (T, d_t)) that serves the stored states.

  <dir>/targets.bin   records, sequence after sequence
  <dir>/index.json    {"format": 1, "kind", "H" | "k", "V", "meta", "seqs": [{"row0", "T", "sha1"}]} (rewritten
                      atomically at every sequence end: a killed run keeps its finished sequences)

kinds and records (little endian):
  hidden_int8   fp32 scale (row absmax / 127) + H int8                      H + 4 bytes
  hidden_fp16   H fp16                                                       2 H bytes
  topk          k uint32 ids + k fp16 log-probabilities (descending) + fp16 log of the remaining mass (the tail
                bucket; -inf when the top-k holds everything in fp32)       6 k + 2 bytes
The states of a prefix of a stored sequence are its first rows (causal model): TargetReader.hidden(i, 0, T)."""
import hashlib
import json
import os

import numpy as np
import torch

FORMAT = 1


def _dtype(kind, n):
    if kind == "hidden_int8":
        return np.dtype([("s", "<f4"), ("q", "i1", (n,))])
    if kind == "hidden_fp16":
        return np.dtype([("h", "<f2", (n,))])
    if kind == "topk":
        return np.dtype([("ids", "<u4", (n,)), ("lp", "<f2", (n,)), ("tail", "<f2")])
    raise ValueError(f"target kind: hidden_int8 | hidden_fp16 | topk, got {kind!r}")


def sha1_ids(ids):
    return hashlib.sha1(np.ascontiguousarray(torch.as_tensor(ids).cpu().numpy().astype("<i4")).tobytes()).hexdigest()


def topk_logprobs(h, head, k, rows=1024):
    """h (n, H) final-norm states, head (V, H) -> ids (n, k) long, lp (n, k) fp32 descending, tail (n,) fp32 = log of
    the mass outside the top-k. The (rows, V) logits block is the only large temporary."""
    out = []
    for a in range(0, h.shape[0], rows):
        lp = torch.log_softmax((h[a:a + rows].to(head.dtype) @ head.T).float(), -1)
        v, i = torch.topk(lp, k, -1)
        rest = lp.scatter(-1, i, float("-inf"))
        out.append((i, v, torch.logsumexp(rest, -1)))
    return tuple(torch.cat(x) for x in zip(*out))


def topk_full(ids, lp, tail, V):
    """the bucketed distribution a top-k record stands for: (n, V) log-probabilities, the tail mass spread evenly over
    the V - k other tokens."""
    k = ids.shape[-1]
    full = (tail.float() - float(np.log(V - k)))[:, None].expand(-1, V).clone()
    return full.scatter(-1, ids.long(), lp.float())


class TargetWriter:
    def __init__(self, path, kind, n, V=None, meta=None, resume=False):
        """n: hidden size (hidden kinds) or k (topk). resume: append to an existing directory (same kind and n)."""
        os.makedirs(path, exist_ok=True)
        self.path, self.kind, self.n, self.dt = path, kind, n, _dtype(kind, n)
        self.idx = dict(format=FORMAT, kind=kind, n=n, V=V, meta=meta or {}, seqs=[])
        ip, bp = os.path.join(path, "index.json"), os.path.join(path, "targets.bin")
        if resume and os.path.exists(ip):
            old = json.load(open(ip))
            if (old["format"], old["kind"], old["n"]) != (FORMAT, kind, n):
                raise ValueError(f"{path}: holds {old['kind']} / {old['n']}, not {kind} / {n}")
            self.idx = old
        rows = sum(s["T"] for s in self.idx["seqs"])
        self.f = open(bp, "r+b" if (resume and os.path.exists(bp)) else "wb")
        self.f.truncate(rows * self.dt.itemsize)              # drops the records of an unfinished sequence
        self.f.seek(rows * self.dt.itemsize)
        self.row0, self.rows = rows, rows

    def has(self, ids):
        h = sha1_ids(ids)
        return any(s["sha1"] == h for s in self.idx["seqs"])

    def write_hidden(self, h):
        """h (n, H) final-norm hidden states of the next chunk of the current sequence."""
        h = h.float()
        rec = np.empty(h.shape[0], self.dt)
        if self.kind == "hidden_int8":
            s = (h.abs().amax(-1) / 127.0).clamp_min(1e-30)
            rec["s"], rec["q"] = s.cpu().numpy(), torch.round(h / s[:, None]).clamp(-127, 127).to(torch.int8).cpu().numpy()
        else:
            rec["h"] = h.half().cpu().numpy()
        self._put(rec)

    def write_topk(self, ids, lp, tail):
        rec = np.empty(ids.shape[0], self.dt)
        rec["ids"], rec["lp"], rec["tail"] = ids.cpu().numpy(), lp.half().cpu().numpy(), tail.half().cpu().numpy()
        self._put(rec)

    def _put(self, rec):
        self.f.write(rec.tobytes())
        self.rows += rec.shape[0]

    def end_sequence(self, ids):
        T = self.rows - self.row0
        assert T == len(ids), f"sequence of {len(ids)} tokens, {T} records written"
        self.f.flush()
        os.fsync(self.f.fileno())
        self.idx["seqs"].append(dict(row0=self.row0, T=T, sha1=sha1_ids(ids)))
        tmp = os.path.join(self.path, "index.json.tmp")
        json.dump(self.idx, open(tmp, "w"))
        os.replace(tmp, os.path.join(self.path, "index.json"))
        self.row0 = self.rows

    def close(self):
        self.f.close()


class TargetReader:
    def __init__(self, path):
        self.idx = json.load(open(os.path.join(path, "index.json")))
        assert self.idx["format"] == FORMAT
        self.kind, self.n, self.V = self.idx["kind"], self.idx["n"], self.idx["V"]
        rows = sum(s["T"] for s in self.idx["seqs"])
        self.mm = np.memmap(os.path.join(path, "targets.bin"), _dtype(self.kind, self.n), "r", shape=(rows,))
        self.by_sha = {s["sha1"]: i for i, s in enumerate(self.idx["seqs"])}

    def __len__(self):
        return len(self.idx["seqs"])

    def find(self, ids):
        """index of the stored sequence with exactly these tokens, -1 if absent."""
        return self.by_sha.get(sha1_ids(ids), -1)

    def _rows(self, i, a, b):
        s = self.idx["seqs"][i]
        b = s["T"] if b is None else min(b, s["T"])
        assert 0 <= a <= b <= s["T"]
        return self.mm[s["row0"] + a:s["row0"] + b]

    def hidden(self, i, a=0, b=None, device="cpu", dtype=torch.float32):
        r = self._rows(i, a, b)
        if self.kind == "hidden_int8":
            q, s = torch.from_numpy(np.ascontiguousarray(r["q"])).to(device), torch.from_numpy(np.ascontiguousarray(r["s"])).to(device)
            return (q.float() * s[:, None]).to(dtype)
        assert self.kind == "hidden_fp16", f"{self.kind} targets hold no hidden states"
        return torch.from_numpy(np.ascontiguousarray(r["h"])).to(device, dtype)

    def topk(self, i, a=0, b=None, device="cpu"):
        assert self.kind == "topk"
        r = self._rows(i, a, b)
        f = lambda x, dt: torch.from_numpy(np.ascontiguousarray(x).astype(dt)).to(device)
        return f(r["ids"], np.int64), f(r["lp"], np.float32), f(r["tail"], np.float32)


class StoredTeacher:
    """Mercurius-Pipeline teacher interface over stored hidden states: hidden(ids) returns the stored final-norm
    states of exactly these tokens (looked up by their hash; a window that was not prefilled raises KeyError)."""

    def __init__(self, path, head, name="stored", weight=1.0, device="cuda", dtype=torch.bfloat16):
        self.r, self.name, self.weight, self.device, self.dtype = TargetReader(path), name, weight, device, dtype
        assert self.r.kind.startswith("hidden"), "StoredTeacher serves hidden-state targets"
        self.head = head.to(device, dtype)
        assert self.head.shape[1] == self.r.n, (self.head.shape, self.r.n)

    @torch.no_grad()
    def hidden(self, ids):
        i = self.r.find(ids)
        if i < 0:
            raise KeyError(f"no stored teacher states for this window of {len(ids)} tokens")
        return self.r.hidden(i, device=self.device, dtype=self.dtype)
