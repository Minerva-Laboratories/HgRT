"""Minimal GGUF reader (header only, no dependency): tensor table, metadata, and the expert records.

A GGUF expert tensor has shape (row length, rows, experts); expert e is the e-th contiguous slice, so one
routed expert is three slices (gate, up, down) that can be read without repacking the file."""
import struct
from dataclasses import dataclass

# ggml type id -> (name, bytes per block, values per block)
TYPES = {0: ("F32", 4, 1), 1: ("F16", 2, 1), 2: ("Q4_0", 18, 32), 8: ("Q8_0", 34, 32), 12: ("Q4_K", 144, 256),
         13: ("Q5_K", 176, 256), 14: ("Q6_K", 210, 256), 30: ("BF16", 2, 1)}
_SCALAR = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}


@dataclass(frozen=True)
class Tensor:
    name: str
    shape: tuple           # ggml order: (ne0 = row length, ne1, ne2)
    type: int
    offset: int            # absolute byte offset in the file
    nbytes: int

    @property
    def type_name(self):
        return TYPES[self.type][0]


class GGUF:
    def __init__(self, path):
        self.path = path
        with open(path, "rb") as f:
            magic, ver, n_t, n_kv = struct.unpack("<4sIQQ", f.read(24))
            if magic != b"GGUF" or ver < 3:
                raise ValueError(f"{path}: not a GGUF v3 file")

            def rd(fmt):
                return struct.unpack("<" + fmt, f.read(struct.calcsize("<" + fmt)))[0]

            def rstr():
                return f.read(rd("Q")).decode("utf-8", "replace")

            def value(t):
                if t == 8:
                    return rstr()
                if t == 9:
                    et, n = rd("I"), rd("Q")
                    if et in _SCALAR:
                        sz = struct.calcsize("<" + _SCALAR[et])
                        return list(struct.unpack(f"<{n}{_SCALAR[et]}", f.read(n * sz)))
                    return [value(et) for _ in range(n)]
                return rd(_SCALAR[t])

            self.meta = {}
            for _ in range(n_kv):
                k = rstr()
                self.meta[k] = value(rd("I"))
            raw = []
            for _ in range(n_t):
                name = rstr()
                shape = tuple(rd("Q") for _ in range(rd("I")))
                raw.append((name, shape, rd("I"), rd("Q")))
            align = self.meta.get("general.alignment", 32)
            data = (f.tell() + align - 1) // align * align
        self.tensors = {}
        for name, shape, t, off in raw:
            _, bpb, vpb = TYPES[t]
            n = 1
            for s in shape:
                n *= s
            self.tensors[name] = Tensor(name, shape, t, data + off, n // vpb * bpb)

    def arch(self, key):
        return self.meta[f"{self.meta['general.architecture']}.{key}"]


@dataclass(frozen=True)
class ExpertSlices:
    """Byte ranges of one expert's three matrices: ((offset, nbytes, type, rows, row_len), ...) gate, up, down."""
    parts: tuple

    @property
    def nbytes(self):
        return sum(p[1] for p in self.parts)


class ExpertTable:
    def __init__(self, g: GGUF):
        self.path = g.path
        self.n_layers = g.arch("block_count")
        self.n_experts = g.arch("expert_count")
        self.top_k = g.arch("expert_used_count")
        self._t = [[g.tensors[f"blk.{l}.ffn_{p}_exps.weight"] for p in ("gate", "up", "down")]
                   for l in range(self.n_layers)]

    def slices(self, layer, expert):
        parts = []
        for t in self._t[layer]:
            size = t.nbytes // self.n_experts
            parts.append((t.offset + expert * size, size, t.type, t.shape[1], t.shape[0]))
        return ExpertSlices(tuple(parts))

    def expert_nbytes(self, layer):
        return sum(t.nbytes for t in self._t[layer]) // self.n_experts
