"""Next-layer expert prediction: layer l+1's own router (norm weight + gate matrix) applied to an earlier
hidden state.  No trained predictor and no fitted parameter.

Points, by lead time: "in" = input of layer l (before its token mixer), "mid" = MoE input of layer l,
"out" = output of layer l.  "midres" adds the mean layer-to-layer residual of the tokens seen so far."""
import numpy as np


def router_logits(h, norm_w, gate_w, eps=1e-6):
    """h (n, d); norm_w (d,) is the effective RMS-norm multiplier (GGUF stores it as such); gate_w (E, d)."""
    h = np.asarray(h, np.float32)
    x = h / np.sqrt((h * h).mean(-1, keepdims=True) + eps) * norm_w
    return x @ gate_w.T


def topn(logits, n):
    idx = np.argpartition(-logits, n - 1, axis=-1)[..., :n]
    order = np.argsort(-np.take_along_axis(logits, idx, -1), axis=-1)
    return np.take_along_axis(idx, order, -1)


def route(logits, k=8):
    """Qwen3.5-MoE router: top-k of the softmax, weights renormalised over the k."""
    ids = topn(logits, k)
    s = np.take_along_axis(logits, ids, -1)
    p = np.exp(s - s[..., :1])
    return ids, (p / p.sum(-1, keepdims=True)).astype(np.float32)
