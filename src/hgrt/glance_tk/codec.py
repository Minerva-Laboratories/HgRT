"""The constants and helpers of Mercurius-Pipeline quant/glance/codec.py that the vendored kernels (kernels.py,
pages_block.py) use; HgRT's own codec is glance_mla.py / the engine's planes."""
import torch

PAGE = 128                  # FoveaKV block = Glance page = kernel tile period
CW = 128                    # latent chunk width
GN = 1024                   # gain table length per chunk (the kernels' row stride)
TAIL_RULES = ("runtime", "sliding")
CODEBOOKS = {"cb4": 4, "cb6": 6}    # nested codebook -> bits of its index (2-bit planes: 2 or 3)
DEFAULT_CODEBOOK = "cb4"            # the Mercurius KV read (4-bit CB4 = NestedCodebook(4, 2)); cb6 is an option


def check_codebook(name):
    if name not in CODEBOOKS:
        raise ValueError(f"glance_foveakv codebook must be one of {tuple(CODEBOOKS)}, got {name!r}")
    return name


def exact_from(qpos, rule="runtime"):
    """First exactly read (non-sink) token of the decode row at position qpos."""
    if rule == "runtime":
        r = (qpos + 1 - PAGE) // PAGE * PAGE
        return r.clamp_min(0) if torch.is_tensor(r) else max(0, r)
    if rule == "sliding":
        r = qpos - (PAGE - 1)
        return r.clamp_min(0) if torch.is_tensor(r) else max(0, r)
    raise ValueError(f"window rule must be one of {TAIL_RULES}, got {rule!r}")
