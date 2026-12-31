"""Model config reading and the kernel constraints. Ported from the FoveaKV paper runner (gpu/runner.py, commit 850d36f)."""
import json, os

DEV = os.environ.get("FOVEAKV_DEVICE", "cuda")     # "cpu": 16-bit-arm adapter tests only (no kernels)


def model_dir():
    return os.environ["FOVEAKV_MODEL_DIR"]


def text_config(d):
    c = json.load(open(os.path.join(d, "config.json")))
    return c.get("text_config", c), c


def configure(d=None, *, require_codec=True):
    """Set FOVEAKV_HEAD_DIM from the model config (must run before gpu.foveakv_gpu is imported)."""
    tc, _ = text_config(d or model_dir())
    heads = tc["num_attention_heads"]
    kv = tc.get("num_key_value_heads", heads)
    if type(heads) is not int or type(kv) is not int or kv <= 0 or heads <= 0 or heads % kv:
        raise ValueError(f"query heads ({heads}) must split evenly across KV heads ({kv})")
    hd = tc.get("head_dim")
    if hd is None:
        hd, remainder = divmod(tc["hidden_size"], heads)
        if remainder:
            raise ValueError("cannot infer a whole head width from hidden_size")
    if type(hd) is not int or hd <= 0:
        raise ValueError("head_dim must be a positive integer")
    G = heads // kv
    if require_codec and (not 1 <= G <= 8 or hd not in (128, 256)):
        raise ValueError(f"codec v2 kernels support groups 1..8 and width 128/256 (got G={G}, hd={hd})")
    os.environ["FOVEAKV_HEAD_DIM"] = str(hd)
    os.environ["FOVEAKV_GQA_GROUP"] = str(G)
    return tc
