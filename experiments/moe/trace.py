"""Routing trace of Qwen3.6-35B-A3B on CPU, layer by layer from the GGUF: the routed experts of every layer and
token, and what the layer's own router predicts from earlier hidden states (hgrt.moe.predict).

Token mixers are the transformers modules (the reference implementation) with the GGUF weights dequantised by
ggml; experts and the shared expert run on ggml's vec_dot kernels.  One layer is resident at a time.  The pass
is checked end to end by the perplexity of the last positions.  Resumable: one file per layer.

    python experiments/moe/trace.py --out DIR [--tokens 1024] [--minutes 18]"""
import argparse
import gc
import os
import sys
import time

sys.modules["fla"] = None      # use the modules' own PyTorch kernels (FLA's need a GPU)

import numpy as np
import torch
from tokenizers import Tokenizer
from transformers.models.qwen3_5_moe import modeling_qwen3_5_moe as M
from transformers.models.qwen3_5_moe.configuration_qwen3_5_moe import Qwen3_5MoeTextConfig

from hgrt.moe import cpu, predict
from hgrt.moe.gguf_index import GGUF, ExpertTable

TEXTS = "/home/alex/Desktop/FoveaKV-paper-work/data/long_texts"
SEGMENTS = ["pg19_262144/pg19_00.txt", "code_32768/code_00.txt", "proofpile_32768/proofpile_00.txt",
            "pg19_262144/pg19_01.txt"]
KH, VH, KD = 16, 32, 128          # GDN key heads, value heads, head width

ap = argparse.ArgumentParser()
ap.add_argument("--gguf", default=os.path.expanduser("~/models-nvme/Qwen3.6-35B-A3B-UD-Q4_K_M.gguf"))
ap.add_argument("--tokenizer", default=None)
ap.add_argument("--out", required=True)
ap.add_argument("--tokens", type=int, default=1024)
ap.add_argument("--minutes", type=float, default=18)
ap.add_argument("--texts", nargs="+", default=[os.path.join(TEXTS, s) for s in SEGMENTS])
a = ap.parse_args()
t0 = time.time()
os.makedirs(a.out, exist_ok=True)
torch.set_num_threads(1)
torch.set_grad_enabled(False)

g = GGUF(a.gguf)
table = ExpertTable(g)
raw = np.memmap(a.gguf, np.uint8, "r")


def bytes_of(name):
    t = g.tensors[name]
    return raw[t.offset:t.offset + t.nbytes]


def weight(name):
    """fp32 torch tensor in torch order (ggml ne reversed)."""
    t = g.tensors[name]
    n = int(np.prod(t.shape))
    if t.type == 0:
        v = np.frombuffer(bytes_of(name).tobytes(), np.float32).copy()
    else:
        v = cpu.dequant(t.type, bytes_of(name), n)
    return torch.from_numpy(v.reshape(t.shape[::-1]))


# ---------------------------------------------------------------- tokens
B, T = len(a.texts), a.tokens
tokfile = os.path.join(a.out, "tokens.npy")
if os.path.exists(tokfile):
    tokens = np.load(tokfile)
    assert tokens.shape == (B, T)
else:
    tp = a.tokenizer
    if tp is None:
        import glob
        tp = glob.glob(os.path.expanduser("~/.cache/huggingface/hub/models--Qwen--Qwen3.5-0.8B/snapshots/*/tokenizer.json"))[0]
    tk = Tokenizer.from_file(tp)
    names = g.meta["tokenizer.ggml.tokens"]
    for i in range(0, 248000, 997):
        assert tk.id_to_token(i) == names[i], (i, tk.id_to_token(i), names[i])
    tokens = np.stack([np.array(tk.encode(open(p, errors="ignore").read()[20000:200000]).ids[:T]) for p in a.texts])
    np.save(tokfile, tokens)
    del tk, names

g.meta = {k: v for k, v in g.meta.items() if not k.startswith("tokenizer.")}      # ~300 MB of strings
gc.collect()

cfg = Qwen3_5MoeTextConfig(
    hidden_size=2048, num_hidden_layers=40, num_attention_heads=16, num_key_value_heads=2, head_dim=256,
    linear_num_key_heads=KH, linear_num_value_heads=VH, linear_key_head_dim=KD, linear_value_head_dim=KD,
    linear_conv_kernel_dim=4, rms_norm_eps=1e-6, num_experts=256, num_experts_per_tok=8,
    moe_intermediate_size=512, shared_expert_intermediate_size=512,
    rope_parameters=dict(rope_type="default", rope_theta=g.arch("rope.freq_base"), partial_rotary_factor=0.25,
                         mrope_section=[11, 11, 10], mrope_interleaved=True))
cfg._attn_implementation = "sdpa"
pos = torch.arange(T).expand(3, B, T)
rope = M.Qwen3_5MoeTextRotaryEmbedding(cfg)(torch.zeros(1), pos)


def rms(x, w):
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6) * w


def ungroup(w, hd, dim=0):
    """GGUF stores value heads tiled [K0..K15, K0..K15]; the transformers module wants them grouped per K head."""
    w = w.movedim(dim, 0)
    rest = w.shape[1:]
    w = w.reshape(VH // KH, KH, hd, *rest).transpose(0, 1).reshape(VH * hd, *rest)
    return w.movedim(0, dim)


def load(mod, name, w):
    p = mod.get_parameter(name)
    assert p.shape == w.shape, (name, p.shape, w.shape)
    parent, _, leaf = name.rpartition(".")
    mod.get_submodule(parent)._parameters[leaf] = torch.nn.Parameter(w, requires_grad=False)


def mixer(l, x):
    pre = f"blk.{l}."
    if l % 4 == 3:
        with torch.device("meta"):
            m = M.Qwen3_5MoeAttention(cfg, l)
        for n, gg in (("q_proj", "attn_q"), ("k_proj", "attn_k"), ("v_proj", "attn_v"), ("o_proj", "attn_output")):
            load(m, n + ".weight", weight(pre + gg + ".weight"))
        for n, gg in (("q_norm", "attn_q_norm"), ("k_norm", "attn_k_norm")):
            load(m, n + ".weight", weight(pre + gg + ".weight") - 1)       # zero-centred module
        m.eval()
        return torch.cat([m(x[b:b + 1], position_embeddings=(rope[0][b:b + 1], rope[1][b:b + 1]),
                            attention_mask=None)[0] for b in range(B)])
    with torch.device("meta"):
        m = M.Qwen3_5MoeGatedDeltaNet(cfg, l)
    qkv = weight(pre + "attn_qkv.weight")
    q = KH * KD
    load(m, "in_proj_qkv.weight", torch.cat([qkv[:2 * q], ungroup(qkv[2 * q:], KD)]))
    load(m, "in_proj_z.weight", ungroup(weight(pre + "attn_gate.weight"), KD))
    load(m, "in_proj_a.weight", ungroup(weight(pre + "ssm_alpha.weight"), 1))
    load(m, "in_proj_b.weight", ungroup(weight(pre + "ssm_beta.weight"), 1))
    load(m, "out_proj.weight", ungroup(weight(pre + "ssm_out.weight"), KD, dim=1))
    load(m, "dt_bias", ungroup(weight(pre + "ssm_dt.bias"), 1))
    load(m, "A_log", torch.log(-ungroup(weight(pre + "ssm_a"), 1)))
    conv = weight(pre + "ssm_conv1d.weight").reshape(2 * q + VH * KD, 4)
    load(m, "conv1d.weight", torch.cat([conv[:2 * q], ungroup(conv[2 * q:], KD)]).unsqueeze(1))
    load(m, "norm.weight", weight(pre + "ssm_norm.weight"))
    m.eval()
    return torch.cat([m(x[b:b + 1]) for b in range(B)])     # one sequence at a time: memory


def moe(l, xm):
    """xm (B*T, d) router input -> (MoE output, routed ids, weights)."""
    pre = f"blk.{l}."
    x = np.ascontiguousarray(xm.numpy(), np.float32)
    logits = x @ weight(pre + "ffn_gate_inp.weight").numpy().T
    ids, p = predict.route(logits, table.top_k)
    y = np.zeros_like(x)
    types = [s[2] for s in table.slices(l, 0).parts]
    for e in range(table.n_experts):
        rows, k = np.nonzero(ids == e)
        if len(rows):
            bufs = [np.asarray(raw[o:o + n]) for o, n, *_ in table.slices(l, e).parts]
            cpu.expert(bufs, types, x, rows, p[rows, k], y)
    mats = []
    inp, h = x, None
    for part in ("gate", "up"):
        t = g.tensors[pre + f"ffn_{part}_shexp.weight"]
        mats.append(cpu.matmul(t.type, bytes_of(t.name), t.shape[1], t.shape[0], inp))
    h = mats[0] / (1 + np.exp(-mats[0])) * mats[1]
    t = g.tensors[pre + "ffn_down_shexp.weight"]
    sh = cpu.matmul(t.type, bytes_of(t.name), t.shape[1], t.shape[0], h)
    gate = 1 / (1 + np.exp(-(x @ weight(pre + "ffn_gate_inp_shexp.weight").numpy())))
    return torch.from_numpy(y + gate[:, None] * sh), ids, p


# ---------------------------------------------------------------- layers
done = 0
while os.path.exists(os.path.join(a.out, f"layer_{done:02d}.npz")):
    done += 1
state = os.path.join(a.out, "state.npz")
prev_in = prev_mid = None
if done:
    z = np.load(state)
    assert int(z["layer"]) == done
    h, prev_in, prev_mid = (torch.from_numpy(z[k]) for k in ("h", "prev_in", "prev_mid"))
else:
    emb = g.tensors["token_embd.weight"]
    row = emb.nbytes // emb.shape[1]
    tab = raw[emb.offset:emb.offset + emb.nbytes].reshape(emb.shape[1], row)
    h = torch.from_numpy(cpu.dequant(emb.type, np.ascontiguousarray(tab[tokens.reshape(-1)]), B * T * emb.shape[0]))
    h = h.reshape(B, T, -1)

last = 0.0
for l in range(done, table.n_layers):
    if time.time() - t0 + last * 1.2 > a.minutes * 60:
        print(f"time limit: {l} layers done, run again to resume", flush=True)
        raise SystemExit(0)
    tl = time.time()
    pre = f"blk.{l}."
    n1, n2 = weight(pre + "attn_norm.weight"), weight(pre + "post_attention_norm.weight")
    mid = h + mixer(l, rms(h, n1))
    tm = time.time() - tl
    xm = rms(mid, n2)
    out, ids, p = moe(l, xm.reshape(B * T, -1))
    res = dict(ids=ids.reshape(B, T, -1).astype(np.int16), p=p.reshape(B, T, -1))
    if l:
        gw = weight(pre + "ffn_gate_inp.weight").numpy()
        nw = n2.numpy()
        # causal mean of the layer-to-layer MoE-input residual: tokens strictly before t, per sequence
        d = (mid - prev_mid).double()
        d = ((d.cumsum(1) - d) / torch.arange(T).clamp(min=1)[None, :, None]).float()
        points = {"in": prev_in, "mid": prev_mid, "out": h, "midres": prev_mid + d}
        for name, src in points.items():
            logits = predict.router_logits(src.numpy().reshape(B * T, -1), nw, gw)
            res["pred_" + name] = predict.topn(logits, 24).reshape(B, T, -1).astype(np.int16)
    np.savez(os.path.join(a.out, f"layer_{l:02d}.tmp.npz"), **res)
    prev_in, prev_mid = h, mid
    h = mid + out.reshape(B, T, -1)
    np.savez(state + ".tmp.npz", layer=l + 1, h=h.numpy(), prev_in=prev_in.numpy(), prev_mid=prev_mid.numpy())
    os.replace(state + ".tmp.npz", state)
    os.replace(os.path.join(a.out, f"layer_{l:02d}.tmp.npz"), os.path.join(a.out, f"layer_{l:02d}.npz"))
    raw._mmap.madvise(__import__("mmap").MADV_DONTNEED)
    last = time.time() - tl
    hit = ""
    if l:
        hit = " ".join(f"{k[5:]}={np.mean([[np.isin(i, q[:8]).mean() for i, q in zip(res['ids'][b], res[k][b])] for b in range(B)]):.3f}"
                       for k in res if k.startswith("pred_"))
    print(f"layer {l:2d} {'attn' if l % 4 == 3 else 'gdn '} mixer {tm:.1f}s total {last:.1f}s top8-in-top8 {hit}", flush=True)

# ---------------------------------------------------------------- check: perplexity of the last positions
n_eval = 48
hn = rms(h[:, -n_eval - 1:-1], weight("output_norm.weight")).reshape(B * n_eval, -1)
o = g.tensors["output.weight"]
logits = torch.from_numpy(cpu.matmul(o.type, bytes_of(o.name), o.shape[1], o.shape[0], hn.numpy()))
tgt = torch.from_numpy(tokens[:, -n_eval:].reshape(-1))
nll = torch.nn.functional.cross_entropy(logits, tgt, reduction="none").reshape(B, n_eval)
acc = (logits.argmax(-1) == tgt).reshape(B, n_eval).float()
for s, name in enumerate(a.texts):
    print(f"CHECK {os.path.basename(name)} ppl {float(nll[s].mean().exp()):.2f} top1 {float(acc[s].mean()):.2f}")
