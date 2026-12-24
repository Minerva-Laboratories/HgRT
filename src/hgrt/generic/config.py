"""Model config reading and the kernel constraints. Ported from the FoveaKV paper runner (gpu/runner.py, commit 850d36f)."""
import json, os

DEV = os.environ.get("FOVEAKV_DEVICE", "cuda")     # "cpu": 16-bit-arm adapter tests only (no kernels)


def model_dir():
    return os.environ["FOVEAKV_MODEL_DIR"]


def text_config(d):
    c = json.load(open(os.path.join(d, "config.json")))
    return c.get("text_config", c), c


def configure(d=None):
    """Set FOVEAKV_HEAD_DIM from the model config (must run before gpu.foveakv_gpu is imported)."""
    tc, _ = text_config(d or model_dir())
    hd = tc.get("head_dim") or tc["hidden_size"] // tc["num_attention_heads"]
    G = tc["num_attention_heads"] // tc["num_key_value_heads"]
    assert 4 <= G <= 8 and hd in (128, 256), f"kernels need GQA group 4..8 and head_dim 128/256 (got G={G}, hd={hd})"
    os.environ["FOVEAKV_HEAD_DIM"] = str(hd)
    os.environ["FOVEAKV_GQA_GROUP"] = str(G)
    return tc
