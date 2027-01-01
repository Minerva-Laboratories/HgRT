"""Prefill statistics shared by resident, hosted and progressive page caches."""
import torch


def query_gram(q, first, kv_heads):
    """Return the FP32 Gram sum and sample count per KV head for this chunk.

    Contiguous positions start at the Python offset first. Slicing from the
    first multiple of four avoids building a CUDA mask with a dynamic length.
    Explicit position tensors remain supported for irregular inputs.
    """
    samples = q[:, (-first) % 4::4] if isinstance(first, int) else q[:, first % 4 == 0]
    x = samples.float().reshape(kv_heads, -1, q.shape[-1])
    if not x.shape[1]:
        return None, 0
    with torch.autocast(q.device.type, enabled=False):
        return x.transpose(1, 2) @ x, x.shape[1]
