"""Greedy generation through one read. Ported from the FoveaKV paper runner (gpu/eval_bench.py generate / stop_ids /
cache_bytes, commit 850d36f); same token loop. It returns token ids (text is the caller's), and the CUDA-graph
decoder is an argument (default off) instead of the BENCH_GRAPH environment variable."""
import torch

from ..deps import foveakv_gpu
from .adapters import Dense16
from .config import DEV
from .graph import GraphDecoder


def stop_ids(R):
    from transformers import GenerationConfig
    ids = {R.tok.eos_token_id}
    try:
        e = GenerationConfig.from_pretrained(R.dir).eos_token_id
        ids |= set(e if isinstance(e, list) else [e])
    except Exception:
        pass
    for t in ("<|im_end|>", "<|endoftext|>", "<|eot_id|>", "<|end_of_text|>", "</s>"):
        i = R.tok.convert_tokens_to_ids(t)
        if isinstance(i, int) and i != R.tok.unk_token_id:
            ids.add(i)
    return {i for i in ids if i is not None}


def cache_bytes(caches):
    """Persistent cache memory of one read (all layers): stored bytes (GPU + host), scratch excluded."""
    tot = 0
    for c in caches.values():
        if hasattr(c, "nbytes"):
            tot += c.nbytes()
        elif isinstance(c, Dense16):
            tot += 2 * c.n * c.Hkv * c.D * 2
        else:
            f = foveakv_gpu().footprint(c)
            tot += f["gpu"] + f["host"]
    return tot


@torch.no_grad()
def generate(R, scheme, snap, suf_ids=(), max_new=64, stops=(), graph=False, info=None, *, consume_snapshot=False):
    """Decode the prompt suffix through the read's cache, then greedy generation -> list of token ids.
    graph: piecewise CUDA-graph decode (GraphDecoder; only with an empty suffix, as in the paper runner).
    info: optional dict, filled with cache_bytes and read_bits after decoding.
    consume_snapshot: transfer ownership of one-shot prefill buffers to this decode.
    The default leaves snapshots available for other read policies."""
    options = {"consume_snapshot": True} if consume_snapshot else {}
    caches = R.build(scheme, snap, extra=len(suf_ids) + max_new + 8, **options)
    use_graph = graph and not len(suf_ids)
    if use_graph:
        if getattr(R, "gd", None) is None:
            R.gd = GraphDecoder(R)
        R.gd.start(snap["lin"]) if R.lin_ids else None
        lin = None
    else:
        lin = snap["lin"].clone() if R.lin_ids else None
    pos = snap["T"]
    if len(suf_ids):
        h = R.forward(torch.as_tensor(suf_ids, device=DEV).long(), pos, caches, lin, prefill=False)
        pos += len(suf_ids)
        nxt = int(R.logits(h[-1:])[0].argmax())
    else:
        nxt = int(snap["last_logits"].argmax())
    if consume_snapshot:
        del snap["lin"], snap["last_logits"]
    out = []
    while nxt not in stops and len(out) < max_new:
        out.append(nxt)
        # Diagnostic callers include the final appended token in cache accounting.
        if len(out) == max_new and info is None:
            break
        if use_graph:
            nxt = R.gd.step(nxt, pos, caches)
        else:
            h = R.forward(torch.tensor([nxt], device=DEV), pos, caches, lin, prefill=False)
            nxt = int(R.logits(h[-1:])[0].argmax())
        pos += 1
    if info is not None:
        info["read_bits"] = sum(c.read_bits() for c in caches.values()) / len(caches)
        info["cache_bytes"] = cache_bytes(caches)
    return out
