"""KV storage tier (option, off by default): the FoveaKV code planes of a SparsePage + FoveaKV cache stored as page
records in a file (meant for an NVMe drive), with an LRU cache of records in pinned host memory.

Placement with the tier on (moe.glance_stack memory mode, tier="nvme"):
  VRAM         SparsePage summaries, block means, page 0, the exact window, the VRAM page cache (memory mode's)
  pinned host  an LRU cache of page records: host_pages slots per KV head (default 6 x the kept set)
  file         every page record (planes khi, klo, vhi, vlo, kg8, vg8 of one page of one KV head, 4 KiB-aligned),
               written once when the page is encoded (or re-encoded by clustering)

Decode step, per layer (all inside the captured decode graph): the selection reads only the summaries (VRAM); the
VRAM page cache (glance_ops page_cache) lists its misses; the miss list is copied to pinned memory and a host node
(cudaLaunchHostFunc -> Store.resolve) maps every missed page to a host cache slot, reading the records that are not
cached from the file (thread pool, pread); then the existing fetch_planes kernel copies the slots to the VRAM cache
(the block means come from VRAM with the original miss list). With margin > 0 a second selection at
keep x (1 + margin) is copied out and a host node queues reads of its pages not cached (Store.prefetch, returns at
once): pages just below the cut are loaded before the step that needs them.

Exactness: every read returns the bytes written for that page, so the attention output equals memory mode's without
the tier (same kernels, same inputs). The step waits for its own misses; it never reads a page late or approximately.

Off: no object of this module exists and no code path changes (moe.glance_stack checks `self.tier`).

Python side here: building the extension (csrc/kvtier.cpp), the host arenas, and TierPlane, which stands in for a
plane tensor (H, Tcap, ...) in the cache so the existing slicing reads and writes (FoveaKV's encode, kvstore's
prefill reads, the reference read) go through the tier unchanged."""
import os
import tempfile

import torch

BLK = 128
_EXT = {}


def ext():
    """JIT build of csrc/kvtier.cpp (host code only; with CUDA present the host-node launchers are compiled in)"""
    cuda = torch.cuda.is_available()
    if cuda not in _EXT:
        from .ext_load import load
        if cuda and "TORCH_CUDA_ARCH_LIST" not in os.environ:     # (no device code; the build wants a list)
            major, minor = torch.cuda.get_device_capability()
            os.environ["TORCH_CUDA_ARCH_LIST"] = f"{major}.{minor}"
        bd = os.path.join(os.environ.get("HGRT_BUILD_DIR", os.path.expanduser("~/.cache/hgrt")),
                          "kvtier_cuda" if cuda else "kvtier_cpu")
        os.makedirs(bd, exist_ok=True)
        src = os.path.join(os.path.dirname(os.path.abspath(__file__)), "csrc", "kvtier.cpp")
        # torch.utils.cpp_extension selects the standard required by its headers.
        flags = ["-O2"] + (["-DKVTIER_CUDA"] if cuda else [])
        _EXT[cuda] = load("hgrt_kvtier_cuda" if cuda else "hgrt_kvtier_cpu", [src], build_directory=bd,
                          extra_cflags=flags, with_cuda=cuda, verbose=bool(os.environ.get("HGRT_BUILD_VERBOSE")))
    return _EXT[cuda]


class KVTier:
    """page records of planes `names` (each (H, Tcap, *row) like the cache's tensors `like`) in a file under
    `path_dir`, host LRU cache of `host_pages` pages per KV head.

    path_dir   directory of the record file (default: HGRT_KV_TIER_DIR, else the system temp dir); the file is
               created there and removed when the tier is closed
    threads    I/O threads (pread); direct: O_DIRECT when the file system takes it (else buffered I/O)
    pinned     host arenas in pinned memory (needed for the GPU path; False for CPU-only use)"""

    def __init__(self, names, like, H, Tcap, host_pages, path_dir=None, threads=4, direct=True, pinned=True):
        assert Tcap % BLK == 0 and host_pages >= 1
        self.names, self.H, self.Tcap, self.NP = tuple(names), H, Tcap, Tcap // BLK
        self.C = int(min(self.NP, host_pages))
        self.rows, self.dtype, self.rb = {}, {}, []
        for nm, t in zip(self.names, like):
            assert t.shape[0] == H and t.shape[1] == Tcap, (nm, tuple(t.shape))
            self.rows[nm], self.dtype[nm] = tuple(t.shape[2:]), t.dtype
            row = 1
            for s in t.shape[2:]:
                row *= int(s)
            self.rb.append(BLK * row * t.element_size())
            assert self.rb[-1] % 16 == 0, nm                          # fetch_planes copies 16-byte words
        mk = lambda nm: torch.zeros((H, self.C * BLK) + self.rows[nm], dtype=self.dtype[nm])
        self.arena = {nm: (mk(nm).pin_memory() if pinned else mk(nm)) for nm in self.names}
        d = path_dir or os.environ.get("HGRT_KV_TIER_DIR") or tempfile.gettempdir()
        os.makedirs(d, exist_ok=True)
        fd, self.path = tempfile.mkstemp(prefix="hgrt-kvtier-", suffix=".rec", dir=d)
        os.close(fd)
        self.store = ext().Store(self.path, H, self.NP, self.rb, self.C, [self.arena[nm] for nm in self.names],
                                 int(threads), bool(direct))
        self._stage = None
        self._memo = None

    # ------------------------------------------------------------------------------------------- plane stand-ins
    def plane(self, nm):
        return TierPlane(self, nm)

    def staging(self, a, b):
        """context: the encode's writes plane[:, a:b] = x of every plane are collected and stored as whole records
        when it exits"""
        return _Staging(self, a, b)

    def _write_rows(self, nm, a, b, x):
        st = self._stage
        assert st is not None and (st.a, st.b) == (a, b), \
            f"kv tier: plane {nm} written at [{a}, {b}) outside the encode's staging"
        st.parts[nm] = x.detach().to("cpu", self.dtype[nm]).contiguous()

    def _commit(self, a, b, parts, insert=True):
        assert a % BLK == 0 and b % BLK == 0, (a, b)
        missing = [nm for nm in self.names if nm not in parts]
        assert not missing, f"kv tier: encode [{a}, {b}) did not write {missing}"
        self._memo = None
        self.store.write(a // BLK, b // BLK, [parts[nm] for nm in self.names], insert)

    def read_pages(self, h, pages, insert=False):
        """pages ((n,) long) of KV head h -> {plane: (n * 128, *row)} host tensors"""
        pages = pages.to("cpu", torch.long).contiguous()
        out = {nm: torch.empty((len(pages) * BLK,) + self.rows[nm], dtype=self.dtype[nm]) for nm in self.names}
        if len(pages):
            self.store.read(int(h), pages, [out[nm] for nm in self.names], bool(insert))
        return out

    def _rows(self, a, b):
        """rows [a, b) of every head and plane (whole pages; read once for the planes of one call site)"""
        assert a % BLK == 0 and b % BLK == 0, f"kv tier: rows [{a}, {b}) not page-aligned"
        key = ("rows", a, b)
        if self._memo is None or self._memo[0] != key:
            pages = torch.arange(a // BLK, b // BLK)
            per = [self.read_pages(h, pages) for h in range(self.H)]
            self._memo = (key, {nm: torch.stack([p[nm] for p in per]) for nm in self.names})
        return self._memo[1]

    def _tok(self, h, tok):
        """rows tok ((n,) long, any order) of KV head h; the pages they touch are read once (through the host cache:
        the prefill's kept pages warm it for decode)"""
        tok = tok.to("cpu", torch.long)
        m = self._memo
        if m is not None and m[0][0] == "tok" and m[0][1] == h and torch.equal(m[0][2], tok):
            return m[1]
        pages, inv = torch.unique(tok // BLK, return_inverse=True)
        got = self.read_pages(h, pages, insert=True)
        idx = inv * BLK + tok % BLK
        out = {nm: got[nm].index_select(0, idx) for nm in self.names}
        self._memo = (("tok", h, tok.clone()), out)
        return out

    # ------------------------------------------------------------------------------------------- state
    def forget_from(self, page):
        """pages >= page are dropped (a rollback re-encodes them)"""
        self._memo = None
        self.store.forget_from(int(page))

    def snapshot(self):
        """the stored records as host tensors {n, planes}; restore() writes them back (kvstore.dump / restore)"""
        self.store.drain()
        w = self.store.written_mask()
        assert all(torch.equal(w[0], w[h]) for h in range(self.H)), "kv tier: heads written unevenly"
        pages = w[0].nonzero().view(-1)
        n = int(pages.max()) + 1 if len(pages) else 0
        assert len(pages) == n, "kv tier: snapshot of a non-prefix page set"
        per = [self.read_pages(h, torch.arange(n)) for h in range(self.H)]
        return {"n": n, "planes": {nm: torch.stack([p[nm] for p in per]) for nm in self.names}}

    def restore(self, snap):
        self.forget_from(0)
        n = snap["n"]
        if n:
            self.store.write(0, n, [snap["planes"][nm].contiguous() for nm in self.names], False)

    def stats(self):
        return dict(self.store.stats())

    def error(self):
        return self.store.error()

    def close(self):
        if getattr(self, "store", None) is not None:
            self.store.drain()
            self.store = None
            try:
                os.unlink(self.path)
            except OSError:
                pass

    def __del__(self):
        self.close()


class _Staging:
    def __init__(self, tier, a, b):
        self.tier, self.a, self.b, self.parts = tier, a, b, {}

    def __enter__(self):
        assert self.tier._stage is None, "kv tier: nested encode staging"
        self.tier._stage = self
        return self

    def __exit__(self, et, ev, tb):
        self.tier._stage = None
        if et is None:
            self.tier._commit(self.a, self.b, self.parts)
        return False


class _Head:
    """plane[h]: index_select(0, tok) (kvstore.decode_tok)"""
    device = torch.device("cpu")

    def __init__(self, plane, h):
        self.plane, self.h = plane, h

    def index_select(self, dim, tok):
        assert dim == 0
        return self.plane.tier._tok(self.h, tok)[self.plane.nm]


class TierPlane:
    """stands in for a plane tensor (H, Tcap, *row) of the cache: plane[:, a:b] reads / writes whole pages through
    the tier, plane[h].index_select(0, tok) gathers rows. Kernels never get this object: the GPU reads the host
    arenas only (memory mode's fetch)."""
    device = torch.device("cpu")

    def __init__(self, tier, nm):
        self.tier, self.nm = tier, nm
        self.shape = torch.Size((tier.H, tier.Tcap) + tier.rows[nm])
        self.dtype = tier.dtype[nm]

    def dim(self):
        return len(self.shape)

    def element_size(self):
        return torch.empty((), dtype=self.dtype).element_size()

    def _range(self, idx):
        if isinstance(idx, tuple) and len(idx) == 2 and idx[0] == slice(None) and isinstance(idx[1], slice):
            a, b, st = idx[1].indices(self.shape[1])
            if st == 1:
                return a, b
        raise TypeError(f"kv tier plane {self.nm}: index {idx!r} (supported: [:, a:b], [h].index_select(0, tok))")

    def __getitem__(self, idx):
        if isinstance(idx, int):
            return _Head(self, idx)
        a, b = self._range(idx)
        return self.tier._rows(a, b)[self.nm]

    def __setitem__(self, idx, x):
        a, b = self._range(idx)
        self.tier._write_rows(self.nm, a, b, x)

    def __repr__(self):
        return f"TierPlane({self.nm}, shape={tuple(self.shape)}, dtype={self.dtype})"
