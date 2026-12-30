"""Save / load the full decode state of a PackedMercuriusEngine (resume a conversation without a new prefill).

    engine.save_state(path)     # after prefill (+ calibrate_fovea) or at any decode step
    engine.load_state(path)     # into an engine built with the same options and checkpoint

path is a directory: state.safetensors (the tensors) + manifest.json (format version, engine options, checkpoint
hash, position and the Python-side flags). Load refuses a different format version, checkpoint or engine
configuration (Tmax may differ if it holds the saved position).

What is saved: per MLA layer the cache state its read uses (exact cache / exact_offload host cache and ring; FoveaKV
codes, refinement planes (pinned host when offloaded), gain codes, block means, exact ring, sinks, 1 / rms, the
codecs' gain ranges; Glance layout map, page summaries, page 0, planes / host page records, page-cache slots and
counters, plus stride-four queries for the clustered layout), per GDN-2 layer the recurrent and conv states, the MTP head's cache, and the engine's position / last
pick / logits / normed hidden row. Weights are never written. Token- / block- / page-indexed buffers are written only
up to the position (rounded up to a 128-token block), so the file grows with the conversation, not with Tmax.

The file is written and read streaming: a safetensors header computed from shapes, then each tensor in slices through
one pinned staging buffer (host-resident tensors are written from / read into their own memory), so no second copy of
the state is made in RAM. Load copies into the engine's existing buffers in place (pinned host buffers stay pinned) and
drops the captured CUDA graphs (recaptured on the next decode step).
"""
import hashlib
import json
import os
import time

import torch

FORMAT, VERSION = "hgrt-mercurius-state", 1
STAGE = 64 << 20                                      # bytes per staging slice
DT = {torch.float32: "F32", torch.float16: "F16", torch.bfloat16: "BF16", torch.int64: "I64", torch.int32: "I32",
      torch.int16: "I16", torch.int8: "I8", torch.uint8: "U8", torch.bool: "BOOL"}
TD = {v: k for k, v in DT.items()}
GDN_KEYS = ("conv", "S")
# MLA layer keys holding state; how each is trimmed to the position: "tok" dim 0 by token, "blk" dim 0 by 128-token
# block, "page1" dim 1 by page, None whole
MLA_KEYS = {"kr": "tok", "c": "tok", "ir": "tok", "xh": "tok", "x_ring_r": None, "x_ring_c": None,
            "f_cc": "tok", "f_cr": "tok", "f_ccr": "tok", "f_crr": "tok", "f_gc": "tok", "f_gr": "tok", "f_ir": "tok",
            "f_Mc": "blk", "f_Mr": "blk", "f_ring_c": None, "f_ring_r": None, "f_sink_c": None, "f_sink_r": None,
            "g_cc": "tok", "g_rc": "tok", "g_c2": "tok", "g_c3": "tok", "g_r2": "tok", "g_r3": "tok",
            "g_hrec": "blk", "g_tmap": "tok", "g_mu": "page1", "g_U": "page1", "g_lr": "page1", "g_sq": "page1",
            "g_ss": "page1", "g_p0c": None, "g_p0r": None, "g_nsum": None, "g_n": None, "g_S": None,
            "g_cache": None, "g_pslot": "blk", "g_spage": None, "g_sstamp": None, "g_pused": None, "g_stepc": None,
            "g_miss": None, "g_nmiss": None, "g_pcie": None}
ENGINE_KEYS = ("pos", "pick", "logits", "hn", "posM", "toks")
MTP_KEYS = {"K": "tok", "Vc": "tok", "pos": None}
# the MTP head's FoveaKV cache (mtp_kv "foveakv"): codes / gains by token and block means by block along dim 1, the raw
# tail whole; its lengths n / n_comp in the flags
MTP_FKV_KEYS = {"khi": "tok1", "vhi": "tok1", "klo": "tok1", "vlo": "tok1", "kg16": "tok1", "vg16": "tok1",
                "kg8": "tok1", "vg8": "tok1", "kmu": "blk1", "vmu": "blk1", "kraw": None, "vraw": None,
                "kfirst": None, "vfirst": None}              # codec v2: the exact first block


def _ckpt_hash(path):
    """the checkpoint's identity: export-manifest files_sha256 of the weights (+ config), else size / mtime / config."""
    man = os.path.join(path, "export-manifest.json")
    if os.path.exists(man):
        m = json.load(open(man))
        fs = m.get("files_sha256", {})
        if "model.safetensors" in fs:
            return "sha256:" + fs["model.safetensors"] + "/" + fs.get("config.json", "")
    h = hashlib.sha256(open(os.path.join(path, "config.json"), "rb").read())
    st = os.stat(os.path.join(path, "model.safetensors"))
    h.update(f"{st.st_size}".encode())
    return "cfg-size:" + h.hexdigest()


def _entries(e):
    """(name, tensor, trim) of every state tensor of the engine."""
    out = []
    for i, d in enumerate(e.layers):
        if d["kind"] == "gdn2":
            out += [(f"l{i}.{k}", d[k], None) for k in GDN_KEYS]
            continue
        for k, trim in MLA_KEYS.items():
            # The compute backend's new refinement counter is telemetry only. Keep its state compatible
            # with older snapshots. Memory snapshots already include the cache overflow counter.
            if k == "g_pcie" and "g_hrec" not in d:
                continue
            v = d.get(k)
            if isinstance(v, torch.Tensor) and v.numel():
                out.append((f"l{i}.{k}", v, trim))
        for k in ("cod_c", "cod_r"):
            cod = d.get(k)
            if cod is not None:
                out += [(f"l{i}.{k}.lo", cod.lo, None), (f"l{i}.{k}.span", cod.span, None)]
    out += [(f"e.{k}", getattr(e, k), None) for k in ENGINE_KEYS]
    if e.mtp is not None:
        c = e.mtp.get("fkv")
        if c is None:
            out += [(f"mtp.{k}", e.mtp[k], t) for k, t in MTP_KEYS.items()]
        else:
            for k, t in MTP_FKV_KEYS.items():
                v = getattr(c, k, None)
                if isinstance(v, torch.Tensor) and v.numel() and (t is None or (v.dim() > 1 and v.shape[1] >= c.cap // 128)):
                    out.append((f"mtp.fkv.{k}", v, t))
    return out


def _trimmed(t, trim, n, Tmax):
    """the saved part of t: tokens < n rounded up to a block (token / block / page-indexed buffers sized by Tmax)."""
    nt = -(-n // 128) * 128
    nb = nt // 128 + 1
    if trim == "tok" and t.shape[0] >= Tmax:
        return t[:min(t.shape[0], nt)]
    if trim == "blk" and t.shape[0] >= -(-Tmax // 128):
        return t[:min(t.shape[0], nb)]
    if trim in ("page1", "blk1") and t.dim() > 1 and t.shape[1] >= -(-Tmax // 128):
        return t[:, :min(t.shape[1], nb)]
    if trim == "tok1" and t.dim() > 1 and t.shape[1] >= Tmax:
        return t[:, :min(t.shape[1], nt)]
    return t


def _flags(e):
    f = {k: getattr(e, k) for k in ("fovea_on", "f_enc", "f_pfmode", "Pcap", "x_hidden_used") if hasattr(e, k)}
    f["g_clu"] = {str(i): bool(d["g_clu"]) for i, d in enumerate(e.layers) if "g_clu" in d}
    f["x_read_B"] = getattr(e, "x_read_B", 0)
    f["g_query_split"] = _query_split(e)
    if f["g_query_split"] and getattr(e, "g_t1", None) is not None:
        f["g_t1"] = list(e.g_t1)
    c = e.mtp.get("fkv") if getattr(e, "mtp", None) is not None else None
    if c is not None:
        f["mtp_fkv_n"] = [int(c.n), int(c.n_comp), int(getattr(c, "raw0", c.n_comp)), int(getattr(c, "off", 0))]
    return f


def _query_split(e):
    """Length of the exact prefix whose queries feed the first clustered page map."""
    if getattr(e, "glance", None) and e.glance.get("pages") == "clustered" and e._g_split():
        return e.config()["prefill_chunk"]
    return 0


def _query_entries(e, n, split, flags, hdr=None):
    """Build bounded targets for the stride-four query samples, allocated only at the exact prefix.

    The file contains just the valid prefix of each layer. Loading into a reused engine must
    discard its old samples, including any layers omitted by a legacy snapshot.
    """
    from math import prod
    items, buffers = [], {}
    loading = hdr is not None
    if not split or not n:
        return items, buffers
    layers = [(i, d) for i, d in enumerate(e.layers) if d["kind"] == "mla"]
    layouts = flags.get("g_clu", {})
    ready = all(layouts.get(str(i), False) for i, _ in layers)
    names = {f"l{i}.g_qst" for i, _ in layers}
    sampled = min(n, split)
    count = (sampled + 3) // 4
    if loading:
        found = {k for k in hdr if k.endswith(".g_qst")}
        if not found and ready and n >= split and not flags.get("g_t1"):
            # Earlier snapshots made after clustering can resume from their fixed layout.
            return items, buffers
        if found != names:
            raise ValueError("state is missing clustering queries needed to build the page map")
    else:
        if ready and n >= split and not flags.get("g_t1") and all("g_qst" not in d for _, d in layers):
            return items, buffers  # re-saving a settled legacy snapshot
    head_count, width = e.b_qr.shape[-2:]
    dtype = torch.promote_types(e.b_qr.dtype, e.b_ql.dtype)
    for i, d in layers:
        name = f"l{i}.g_qst"
        shape = (head_count, (split + 3) // 4, width + d["r"])
        if loading:
            h = hdr[name]
            a, b = h["data_offsets"]
            expected = (head_count, count, shape[2])
            if tuple(h["shape"]) != expected or h["dtype"] != DT[dtype] or b - a != prod(expected) * dtype.itemsize:
                raise ValueError(f"state tensor {name} has incompatible query statistics")
            host = layouts.get(str(i), False) and e.glance.get("qstats", "host") == "host"
            device = torch.device("cpu") if host else e.b_qr.device
            t = d.get("g_qst")
            if t is None or tuple(t.shape) != shape or t.device != device or t.dtype != dtype:
                t = torch.zeros(shape, dtype=dtype, device=device)
            buffers[i] = t
        else:
            t = d.get("g_qst")
            if t is None or tuple(t.shape) != shape or t.dtype != dtype:
                raise ValueError(f"state tensor {name} is unavailable or incompatible")
        items.append((name, t[:, :count], None))
    return items, buffers


def _bytes_view(t):
    """a contiguous CPU uint8 view of a host tensor (no copy)"""
    return t.contiguous().view(-1).view(torch.uint8)


@torch.no_grad()
def save_state(e, path):
    """write the engine's decode state to directory path -> dict(bytes, tokens, seconds)"""
    t0 = time.time()
    torch.cuda.synchronize()
    os.makedirs(path, exist_ok=True)
    n = int(e.pos)
    items = [(name, _trimmed(t, trim, n, e.Tmax)) for name, t, trim in _entries(e)]
    flags = _flags(e)
    queries, _ = _query_entries(e, n, flags["g_query_split"], flags)
    items.extend((name, t) for name, t, _ in queries)
    hdr, off = {}, 0
    for name, t in items:
        nb = t.numel() * t.element_size()
        hdr[name] = {"dtype": DT[t.dtype], "shape": list(t.shape), "data_offsets": [off, off + nb]}
        off += nb
    hdr["__metadata__"] = {"format": FORMAT, "version": str(VERSION)}
    hb = json.dumps(hdr, separators=(",", ":")).encode()
    hb += b" " * (-len(hb) % 8)
    stage = torch.empty(STAGE, dtype=torch.uint8).pin_memory()
    with open(os.path.join(path, "state.safetensors.tmp"), "wb") as f:
        f.write(len(hb).to_bytes(8, "little"))
        f.write(hb)
        for name, t in items:
            if not t.is_cuda:
                f.write(memoryview(_bytes_view(t).numpy()))
                continue
            flat = t.contiguous().view(-1).view(torch.uint8) if t.is_contiguous() else None
            if flat is None:                              # a strided slice (page1): one row block at a time
                for j in range(t.shape[0]):
                    rb = t[j].contiguous().view(-1).view(torch.uint8)
                    stage[:rb.numel()].copy_(rb)
                    f.write(memoryview(stage[:rb.numel()].numpy()))
                continue
            for a in range(0, flat.numel(), STAGE):
                b = min(flat.numel(), a + STAGE)
                stage[:b - a].copy_(flat[a:b])
                f.write(memoryview(stage[:b - a].numpy()))
    man = {"format": FORMAT, "version": VERSION, "engine": e.config(), "checkpoint": _ckpt_hash(e.ckpt_path),
           "pos": n, "flags": flags, "bytes": off + 8 + len(hb)}
    json.dump(man, open(os.path.join(path, "manifest.json.tmp"), "w"), indent=1)
    os.replace(os.path.join(path, "state.safetensors.tmp"), os.path.join(path, "state.safetensors"))
    os.replace(os.path.join(path, "manifest.json.tmp"), os.path.join(path, "manifest.json"))
    return {"bytes": man["bytes"], "tokens": n, "seconds": round(time.time() - t0, 3)}


def _cmp_config(a, b):
    a, b = (json.loads(json.dumps(x)) for x in (a, b))     # as stored (tuples -> lists, int keys -> str)
    for cfg in (a, b):
        cfg.pop("Tmax", None)
        g = cfg.get("glance")
        if isinstance(g, dict) and g.get("mode") in ("compute", "memory"):
            # The original cache backend had no staging or resident override.
            g.setdefault("decode_store", "cache")
            g.setdefault("resident", False)
            g.setdefault("fill", "vram")
            # Prior snapshots omitted the prefill rule. Interpret them as the historical default.
            g["prefill_rule"] = g.get("prefill_rule") or "chunk"
    return a == b


@torch.no_grad()
def load_state(e, path):
    """restore a state written by save_state into this engine (same options and checkpoint) -> dict(bytes, tokens,
    seconds). Raises ValueError on a format, checkpoint or configuration mismatch."""
    t0 = time.time()
    man = json.load(open(os.path.join(path, "manifest.json")))
    if man.get("format") != FORMAT or man.get("version") != VERSION:
        raise ValueError(f"state format {man.get('format')} v{man.get('version')} != {FORMAT} v{VERSION}")
    if man["checkpoint"] != _ckpt_hash(e.ckpt_path):
        raise ValueError(f"state checkpoint {man['checkpoint']} != this engine's {_ckpt_hash(e.ckpt_path)}")
    if not _cmp_config(man["engine"], e.config()):
        raise ValueError(f"state engine options differ: saved {man['engine']} vs this engine {e.config()}")
    n = man["pos"]
    if type(n) is not int or n < 0 or n + 1 > e.Tmax:
        raise ValueError(f"state position {n} does not fit Tmax {e.Tmax}")
    fl = man["flags"]
    split = _query_split(e)
    if fl.get("g_query_split", split) != split:
        raise ValueError("state has a different exact prefix for clustering")
    trans = fl.get("g_t1")
    if trans is not None and (not split or not isinstance(trans, list) or len(trans) != 2
                              or any(type(x) is not int for x in trans) or trans[0] != split
                              or not 0 <= trans[1] <= trans[0]):
        raise ValueError("invalid pending clustering transition")
    ents = {name: (t, trim) for name, t, trim in _entries(e)}
    stage = torch.empty(STAGE, dtype=torch.uint8).pin_memory()
    with open(os.path.join(path, "state.safetensors"), "rb") as f:
        hl = int.from_bytes(f.read(8), "little")
        hdr = json.loads(f.read(hl))
        base = 8 + hl
        names = [k for k in hdr if k != "__metadata__"]
        queries, buffers = _query_entries(e, n, split, fl, hdr)
        ents.update((name, (t, trim)) for name, t, trim in queries)
        if set(names) != set(ents):
            raise ValueError(f"state tensors differ from this engine's: {sorted(set(names) ^ set(ents))[:8]}")
        order = sorted(names, key=lambda k: hdr[k]["data_offsets"][0])
        # Verify contiguous byte ranges, including the final one, before touching live buffers.
        size = os.fstat(f.fileno()).st_size
        end = 0
        destinations = {}
        for name in order:
            h = hdr[name]
            a, b = h["data_offsets"]
            t, trim = ents[name]
            count = 1
            for dim in h["shape"]:
                if type(dim) is not int or dim < 0:
                    raise ValueError(f"state tensor {name} has an invalid shape")
                count *= dim
            if (type(a) is not int or type(b) is not int or a != end or b - a != count * t.element_size()
                    or DT[t.dtype] != h["dtype"] or b + base > size):
                raise ValueError(f"state tensor {name} has an invalid byte range or dtype")
            shape = tuple(h["shape"])
            if len(shape) != t.dim():
                raise ValueError(f"state tensor {name} has the wrong number of dimensions")
            if trim in ("page1", "tok1", "blk1"):
                dst = t[:, :shape[1]]
            elif trim in ("tok", "blk"):
                dst = t[:shape[0]]
            else:
                dst = t
            if tuple(dst.shape) != shape:
                raise ValueError(f"state tensor {name} has shape {shape}, expected {tuple(dst.shape)}")
            destinations[name] = dst
            end = b
        if end + base != size:
            raise ValueError("state has trailing data")
        # Previous work can still reference CPU destinations through zero-copy CUDA reads.
        if any(not dst.is_cuda and dst.is_pinned() for dst in destinations.values()):
            torch.cuda.current_stream().synchronize()
        for name in order:
            h = hdr[name]
            dst = destinations[name]
            a0, a1 = h["data_offsets"]
            f.seek(base + a0)
            nb = a1 - a0
            if not dst.is_cuda and dst.is_contiguous():
                f.readinto(memoryview(_bytes_view(dst).numpy()))
                continue
            if not dst.is_cuda and not dst.is_contiguous():   # host dim-1 slice (pinned planes): row by row
                for j in range(dst.shape[0]):
                    rb = dst[j]
                    f.readinto(memoryview(stage[:rb.numel() * rb.element_size()].numpy()))
                    rb.copy_(stage[:rb.numel() * rb.element_size()].view(rb.dtype).view(rb.shape))
                continue
            if not dst.is_contiguous():                   # page1 slice: row by row
                for j in range(dst.shape[0]):
                    rb = dst[j]
                    k = rb.numel() * rb.element_size()
                    f.readinto(memoryview(stage[:k].numpy()))
                    rb.copy_(stage[:k].view(rb.dtype).view(rb.shape))
                continue
            flat = dst.view(-1).view(torch.uint8)
            for a in range(0, nb, STAGE):
                b = min(nb, a + STAGE)
                f.readinto(memoryview(stage[:b - a].numpy()))
                flat[a:b].copy_(stage[:b - a])
                torch.cuda.current_stream().synchronize()   # the stage is reused by the next read
    if hasattr(e, "g_t1") or split:
        e.g_t1 = tuple(trans) if trans is not None else None
    for i, d in enumerate(e.layers):
        if i in buffers:
            d["g_qst"] = buffers[i]
        else:
            d.pop("g_qst", None)
    for k in ("fovea_on", "f_enc", "f_pfmode", "Pcap", "x_hidden_used", "x_read_B"):
        if k in fl:
            setattr(e, k, fl[k])
    for i, v in fl.get("g_clu", {}).items():
        e.layers[int(i)]["g_clu"] = v
    if "mtp_fkv_n" in fl:
        f = e.mtp["fkv"]
        f.n, f.n_comp = fl["mtp_fkv_n"][:2]
        if hasattr(f, "raw0"):
            f.raw0 = fl["mtp_fkv_n"][2]
        if len(fl["mtp_fkv_n"]) > 3 and hasattr(f, "off"):
            f.off = fl["mtp_fkv_n"][3]
    e.graphs = {}                                         # recaptured on the next decode step
    torch.cuda.synchronize()
    return {"bytes": man["bytes"], "tokens": n, "seconds": round(time.time() - t0, 3)}
