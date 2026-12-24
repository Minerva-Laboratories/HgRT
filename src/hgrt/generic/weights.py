"""Quantized weight loading for hgrt.generic: int8 W8A16 checkpoints, FP8 releases, Q8_0 GGUF, 8-bit MoE experts.
Ported from the FoveaKV paper runner (gpu/runner.py, commit 850d36f); no algorithm changes."""
import glob, json, os
import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import DEV


class W8Linear(nn.Module):
    def __init__(self, n_out, n_in, bias):
        super().__init__()
        self.qweight = nn.Parameter(torch.empty(n_out, n_in, dtype=torch.int8), requires_grad=False)
        self.wscale = nn.Parameter(torch.empty(n_out, dtype=torch.bfloat16), requires_grad=False)
        self.bias = nn.Parameter(torch.empty(n_out, dtype=torch.bfloat16), requires_grad=False) if bias else None
        self.in_features, self.out_features = n_in, n_out

    def dequant(self):
        return self.qweight.to(torch.bfloat16) * self.wscale[:, None]

    def forward(self, x):
        sh = x.shape
        x2 = x.reshape(-1, sh[-1]).to(torch.bfloat16)
        if x2.shape[0] == 1:
            y = torch._weight_int8pack_mm(x2.contiguous(), self.qweight, self.wscale)
        else:
            y = x2 @ self.dequant().t()
        if self.bias is not None:
            y = y + self.bias
        return y.view(*sh[:-1], -1)


_W8EXT, _SCRATCH = None, {}


def w8ext():
    """JIT build of csrc/w8.cu, cached under $HGRT_BUILD_DIR (default ~/.cache/hgrt)."""
    global _W8EXT
    if _W8EXT is None:
        from torch.utils.cpp_extension import load
        src = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "csrc", "w8.cu")
        bd = os.path.join(os.environ.get("HGRT_BUILD_DIR", os.path.expanduser("~/.cache/hgrt")), "w8")
        os.makedirs(bd, exist_ok=True)
        _W8EXT = load("hgrt_w8", [src], build_directory=bd, extra_cuda_cflags=["-O3", "-allow-unsupported-compiler"],
                      verbose=bool(os.environ.get("HGRT_BUILD_VERBOSE")))
    return _W8EXT


class W8Q(nn.Module):
    """8-bit weights kept in memory (FOVEAKV_W8_COMPUTE=w8): uint8 codes (int8 or FP8 e4m3) and fp32 scales per
    128-wide k block. Decode rows (<= 8): our W8A16 GEMV (reads 1 byte per weight). More rows (prefill chunks): the
    layer is dequantized into a shared bf16 scratch, then one bf16 GEMM. Values identical to dequant-at-load."""

    def __init__(self, n_out, n_in, bias, fp8, gs=128):
        super().__init__()
        assert n_in % gs == 0, n_in
        self.codes = nn.Parameter(torch.empty(n_out, n_in, dtype=torch.uint8), requires_grad=False)
        self.scale = nn.Parameter(torch.empty(n_out, n_in // gs, dtype=torch.float32), requires_grad=False)
        self.bias = nn.Parameter(torch.empty(n_out, dtype=torch.bfloat16), requires_grad=False) if bias else None
        self.in_features, self.out_features, self.fp8 = n_in, n_out, fp8

    def dequant(self):
        n = self.codes.numel()
        buf = _SCRATCH.get(self.codes.device)
        if buf is None or buf.numel() < n:
            buf = _SCRATCH[self.codes.device] = torch.empty(n, dtype=torch.bfloat16, device=self.codes.device)
        return w8ext().dequant(self.codes, self.scale, self.fp8, buf[:n].view(self.out_features, self.in_features))

    def forward(self, x):
        sh = x.shape
        x2 = x.reshape(-1, sh[-1]).to(torch.bfloat16).contiguous()
        y = w8ext().gemv(x2, self.codes, self.scale, self.fp8) if x2.shape[0] <= 8 else x2 @ self.dequant().t()
        if self.bias is not None:
            y = y + self.bias
        return y.view(*sh[:-1], -1)


class W8Experts(nn.Module):
    """MoE experts kept 8-bit (GGUF Q8_0 codes + its fp16 scale per 32, exact), stacked: gate|up (E, 2I, H), down (E, H, I).
    Same interface as transformers' Qwen3_5MoeExperts: forward(x (T, H), top_k_index (T, k), top_k_weights (T, k)).
    Decode (T*k <= 64): gemv_sel over the selected experts (device indices, no host sync: graph-capturable).
    Prefill: experts dequantized per layer into a bf16 scratch (values identical to dequant-at-load), tokens grouped by
    expert, torch._grouped_mm (or a loop over hit experts if unavailable). Output: sum_k w_k * expert_k(x), fp32 sum."""

    def __init__(self, E, I, H, gs=32):
        super().__init__()
        self.E, self.I, self.H = E, I, H
        self.gu_codes = nn.Parameter(torch.empty(E, 2 * I, H, dtype=torch.uint8), requires_grad=False)
        self.gu_scale = nn.Parameter(torch.empty(E, 2 * I, H // gs, dtype=torch.float16), requires_grad=False)
        self.dn_codes = nn.Parameter(torch.empty(E, H, I, dtype=torch.uint8), requires_grad=False)
        self.dn_scale = nn.Parameter(torch.empty(E, H, I // gs, dtype=torch.float16), requires_grad=False)

    def _deq(self, codes, scale, slot):
        E, N, K = codes.shape
        key = (codes.device, slot)
        buf = _SCRATCH.get(key)
        if buf is None or buf.numel() < codes.numel():
            buf = _SCRATCH[key] = torch.empty(codes.numel(), dtype=torch.bfloat16, device=codes.device)
        out = buf[:codes.numel()].view(E * N, K)
        w8ext().dequant(codes.view(E * N, K), scale.view(E * N, -1), False, out)
        return out.view(E, N, K)

    def forward(self, x, top_k_index, top_k_weights):
        T, H = x.shape
        k = top_k_index.shape[1]
        x2 = x.to(torch.bfloat16).contiguous()
        if T * k <= 64:
            idx = top_k_index.reshape(-1).contiguous()
            h = w8ext().gemv_sel(x2, self.gu_codes, self.gu_scale, idx, k, False)          # (T*k, 2I)
            a = (F.silu(h[:, :self.I]) * h[:, self.I:]).contiguous()
            o = w8ext().gemv_sel(a, self.dn_codes, self.dn_scale, idx, 1, False)            # (T*k, H)
        else:
            flat = top_k_index.reshape(-1)
            order = torch.argsort(flat, stable=True)
            counts = torch.bincount(flat, minlength=self.E)
            xs = x2[order // k]                                                             # (T*k, H) grouped by expert
            gu = self._deq(self.gu_codes, self.gu_scale, "moe_gu")
            dn = self._deq(self.dn_codes, self.dn_scale, "moe_dn")
            if MOE_GROUPED:
                offs = torch.cumsum(counts, 0).to(torch.int32)
                h = torch._grouped_mm(xs, gu.transpose(1, 2), offs=offs)
                a = F.silu(h[:, :self.I]) * h[:, self.I:]
                os_ = torch._grouped_mm(a.contiguous(), dn.transpose(1, 2), offs=offs)
            else:
                os_ = torch.empty(T * k, H, dtype=torch.bfloat16, device=x.device)
                ends = torch.cumsum(counts, 0).tolist()
                b = 0
                for e, end in enumerate(ends):
                    if end > b:
                        h = xs[b:end] @ gu[e].t()
                        os_[b:end] = (F.silu(h[:, :self.I]) * h[:, self.I:]) @ dn[e].t()
                    b = end
            o = torch.empty_like(os_)
            o[order] = os_
        y = (o.view(T, k, H).float() * top_k_weights.view(T, k, 1).float()).sum(1)
        return y.to(x.dtype)


MOE_GROUPED = os.environ.get("FOVEAKV_MOE_GROUPED", "1") == "1"


def block_scale(si, N, K, blk=128):
    """Any release's scale -> (N, K/128) fp32: per-tensor, per-channel (N,1)/(N,), or 128x128 blocks (N/128, K/128)."""
    si = si.float()
    if si.numel() == 1:
        return si.reshape(1, 1).expand(N, K // blk).contiguous()
    if si.dim() == 2 and si.shape[1] == -(-K // blk) and si.shape[0] == -(-N // blk):
        return si.repeat_interleave(blk, 0)[:N].contiguous()
    return si.reshape(N, 1).expand(N, K // blk).contiguous()


def fp8_dequant(w, scale_inv, blk=128):
    """Block-wise FP8 (e4m3, 128x128 blocks, per-block fp32 scale_inv) -> bf16 weights w * scale_inv."""
    N, K = w.shape
    s = scale_inv.float().repeat_interleave(blk, 0)[:N].repeat_interleave(blk, 1)[:, :K]
    return (w.float() * s).to(torch.bfloat16)


def is_interleaved_mistral(cfg):
    return getattr(cfg, "model_type", "") == "mistral" and "sliding_attention" in (getattr(cfg, "layer_types", None) or [])


def as_ministral(cfg):
    """Ministral-8B-Instruct-2410 ships model_type "mistral" + interleaved layer_types; transformers' Mistral class ignores
    layer_types (it would slide every layer); its Ministral class implements the interleaving."""
    from transformers import MinistralConfig
    d = {k: v for k, v in cfg.to_dict().items() if k not in ("model_type", "architectures", "transformers_version")}
    return MinistralConfig(**d)


def load_w8(d):
    """Build the text model on the meta device, swap decoder-layer Linears for W8Linear, load the int8 checkpoint."""
    from safetensors import safe_open
    from transformers import AutoConfig, AutoModelForCausalLM
    cfg = AutoConfig.from_pretrained(d)
    if getattr(cfg, "model_type", "") == "qwen3_5":
        from transformers import Qwen3_5ForCausalLM as Cls
        cfg = cfg.text_config
    elif getattr(cfg, "model_type", "") == "qwen3_5_moe":
        from transformers import Qwen3_5MoeForCausalLM as Cls
        cfg = cfg.text_config
    elif getattr(cfg, "model_type", "") == "mistral3" and getattr(cfg.text_config, "model_type", "") == "ministral3":
        # Ministral-3 (VLM release): text model only; its official rope (YaRN x16 from 16K + llama4 q scaling) as shipped
        from transformers import Ministral3ForCausalLM as Cls
        cfg = cfg.text_config
        assert not os.environ.get("FOVEAKV_YARN"), "Ministral-3 ships its own YaRN; no harness override"
    elif is_interleaved_mistral(cfg):
        from transformers import MinistralForCausalLM as Cls
        cfg = as_ministral(cfg)
    else:
        Cls = None
    cfg.dtype = torch.bfloat16
    yarn = os.environ.get("FOVEAKV_YARN")                # "factor:original_max", e.g. "4:32768" (Qwen3 128K recipe)
    if yarn:
        f, orig = yarn.split(":")
        rp = dict(getattr(cfg, "rope_parameters", None) or {})
        theta = rp.get("rope_theta", getattr(cfg, "rope_theta", None))
        rp.update(rope_type="yarn", factor=float(f), original_max_position_embeddings=int(orig))
        if theta is not None:
            rp["rope_theta"] = theta
        cfg.rope_parameters = rp
        cfg.rope_scaling = rp
        cfg.max_position_embeddings = int(float(f) * int(orig))
    qc = getattr(cfg, "quantization_config", None) or {}
    qc = qc if isinstance(qc, dict) else qc.to_dict()
    fp8 = qc.get("quant_method") in ("fp8", "compressed-tensors")   # FP8 release: weights dequantized to bf16 at load
    fp8_ct = qc.get("quant_method") == "compressed-tensors"
    if fp8_ct:
        # llm-compressor FP8 (e.g. RedHatAI Llama-3.1-8B-Instruct-FP8): weight = fp8 * weight_scale (per tensor or per
        # channel). Its static FP8 activation scales (input_scale) are NOT applied: weight-only 8-bit, like every row
        assert qc.get("format") in ("naive-quantized", "float-quantized"), qc
        for g in qc["config_groups"].values():
            w = g["weights"]
            assert w["num_bits"] == 8 and w["type"] == "float" and w["strategy"] in ("tensor", "channel") and w["symmetric"], g
    elif fp8:
        assert qc.get("weight_block_size") == [128, 128] and qc.get("fmt", "e4m3") == "e4m3", qc
    if fp8:
        cfg.quantization_config = None
        if hasattr(cfg, "quantization_config"):
            delattr(cfg, "quantization_config")
    old = torch.get_default_dtype()
    torch.set_default_dtype(torch.bfloat16)
    with torch.device("meta"):
        m = Cls(cfg) if Cls else AutoModelForCausalLM.from_config(cfg)
    torch.set_default_dtype(old)
    keep8 = os.environ.get("FOVEAKV_W8_COMPUTE", "dequant") == "w8"
    moe = getattr(cfg, "num_experts", 0) > 0
    if moe:
        assert keep8, "MoE: experts are kept 8-bit (bf16 would not fit); set FOVEAKV_W8_COMPUTE=w8"
        for lay in m.model.layers:
            ex = lay.mlp.experts
            with torch.device("meta"):
                lay.mlp.experts = W8Experts(cfg.num_experts, cfg.moe_intermediate_size, cfg.hidden_size)
            del ex
    url_f = os.path.join(d, "gguf_url.txt")         # weights served over the LAN: read once into memory, no mmap
    parts_f = os.path.join(d, "gguf_parts.json")    # one GGUF stored as byte-range parts (local files and/or HTTP ranges)
    is_gguf = bool(glob.glob(os.path.join(d, "*.gguf"))) or os.path.exists(url_f) or os.path.exists(parts_f)
    for name, mod in ([] if (fp8 or is_gguf) and not keep8 else list(m.model.layers.named_modules())):
        for cn, ch in list(mod.named_children()):
            if isinstance(ch, nn.Linear):
                setattr(mod, cn, W8Q(ch.out_features, ch.in_features, ch.bias is not None, fp8, 32 if is_gguf else 128) if keep8 else
                        W8Linear(ch.out_features, ch.in_features, ch.bias is not None))
    w8 = {n for n, mod in m.named_modules() if isinstance(mod, W8Linear)}
    m.foveakv_weights = ("fp8-release (llm-compressor per-tensor W8A8; weights dequantized to bf16 at load, activation scales "
                         "not applied)" if fp8_ct else "fp8-release (128x128 blocks; dequantized to bf16 at load)") if fp8 else "int8 RTN W8A16 (dequantized to bf16 at load)"
    from .w8_format import SKIP, map_key, quantize, is_layer_weight
    on_load = not fp8 and not os.path.exists(os.path.join(d, "w8_manifest.json")) and not is_gguf   # released 16-bit: same RTN at load
    params = dict(m.named_parameters())
    params.update(dict(m.named_buffers()))
    loaded = set()

    def tensors(f):
        with safe_open(f, "pt", device=DEV) as s:
            keys = set(s.keys())
            for k in s.keys():
                if fp8:
                    if k.endswith((".weight_scale_inv", ".weight_scale", ".input_scale")) or SKIP.match(k):
                        continue
                    t = s.get_tensor(k)
                    if t.dtype == torch.float8_e4m3fn and fp8_ct:
                        sk = k + "_scale"
                        if sk in keys:
                            si = s.get_tensor(sk)
                        else:
                            with safe_open(os.path.join(d, fp8_index[sk]), "pt", device=DEV) as s2:
                                si = s2.get_tensor(sk)
                        if keep8:
                            base = map_key(k)[: -len(".weight")]
                            yield base + ".codes", t.view(torch.uint8)
                            yield base + ".scale", block_scale(si, *t.shape)
                            continue
                        si = si.float().reshape(-1, 1) if si.numel() > 1 else si.float().reshape(())
                        yield map_key(k), (t.float() * si).to(torch.bfloat16)
                    elif t.dtype == torch.float8_e4m3fn:
                        sk = k + "_scale_inv"
                        if sk in keys:
                            si = s.get_tensor(sk)
                        else:
                            with safe_open(os.path.join(d, fp8_index[sk]), "pt", device=DEV) as s2:
                                si = s2.get_tensor(sk)
                        if keep8:
                            base = map_key(k)[: -len(".weight")]
                            yield base + ".codes", t.view(torch.uint8)
                            yield base + ".scale", block_scale(si, *t.shape)
                            continue
                        yield map_key(k), fp8_dequant(t, si)
                    else:
                        yield map_key(k), t
                    continue
                if not on_load:
                    t = s.get_tensor(k)
                    if keep8 and k.endswith((".qweight", ".wscale")):
                        base = k.rsplit(".", 1)[0]
                        if k.endswith(".qweight"):
                            yield base + ".codes", t.view(torch.uint8)
                        else:
                            yield base + ".scale", block_scale(t, n_out_of[base], n_in_of[base])
                        continue
                    yield k, t
                    continue
                if SKIP.match(k):
                    continue
                t, mk = s.get_tensor(k), map_key(k)
                if is_layer_weight(mk, t):
                    q, sc = quantize(t)
                    base = mk[: -len(".weight")]
                    if keep8:
                        yield base + ".codes", q.view(torch.uint8)
                        yield base + ".scale", block_scale(sc, *q.shape)
                    else:
                        yield base + ".qweight", q
                        yield base + ".wscale", sc
                else:
                    yield mk, t

    n_out_of = {n: mod.out_features for n, mod in m.named_modules() if isinstance(mod, W8Q)}
    n_in_of = {n: mod.in_features for n, mod in m.named_modules() if isinstance(mod, W8Q)}
    ggufs = ([parts_f] if os.path.exists(parts_f) else [open(url_f).read().strip()] if os.path.exists(url_f)
             else sorted(glob.glob(os.path.join(d, "*.gguf"))))
    if ggufs:
        # public GGUF release (e.g. unsloth Q8_0): every block Linear 8-bit; HF config/tokenizer files sit next to it
        assert len(ggufs) == 1 and not fp8, ggufs
        from .gguf_load import tensors as gguf_tensors
        gname = json.load(open(ggufs[0]))["name"] if ggufs[0].endswith(".json") else os.path.basename(ggufs[0])
        m.foveakv_weights = f"GGUF {gname} (Q8_0, " + (
            "kept 8-bit; W8A16 GEMV decode)" if keep8 else "dequantized to bf16 at load)")
        sources = [((lambda f=ggufs[0]: ((map_key(k), t) for k, t in gguf_tensors(f, cfg, DEV, keep8))), None)]
    else:
        sources = [((lambda f=f: tensors(f)), f) for f in sorted(glob.glob(os.path.join(d, "*.safetensors")))]
    fp8_index = json.load(open(os.path.join(d, "model.safetensors.index.json")))["weight_map"] if fp8 else {}
    for src, _f in sources:
        for k, t in src():
                if keep8 and k.endswith(".weight") and k.rsplit(".", 1)[0] in n_out_of:
                    # a layer Linear the release keeps in 16 bit (e.g. small gates): back to nn.Linear
                    base = k.rsplit(".", 1)[0]; old_mod = m.get_submodule(base)
                    lin = nn.Linear(old_mod.in_features, old_mod.out_features, bias=old_mod.bias is not None,
                                    device="meta", dtype=torch.bfloat16)
                    parent, _, cn = base.rpartition(".")
                    setattr(m.get_submodule(parent), cn, lin)
                    del n_out_of[base]
                    params.pop(base + ".codes", None); params.pop(base + ".scale", None)
                    params[k] = lin.weight
                    if lin.bias is not None:
                        params[base + ".bias"] = lin.bias
                if k not in params:
                    if k == "lm_head.weight" and getattr(cfg, "tie_word_embeddings", False):
                        continue                  # tied: the checkpoint's copy equals embed_tokens.weight
                    raise KeyError(f"checkpoint key {k} not in model")
                mod_name, attr = k.rsplit(".", 1)
                mod = m.get_submodule(mod_name)
                p = getattr(mod, attr)
                assert tuple(p.shape) == tuple(t.shape), (k, p.shape, t.shape)
                if isinstance(p, nn.Parameter):
                    setattr(mod, attr, nn.Parameter(t.to(p.dtype), requires_grad=False))
                else:
                    mod.register_buffer(attr, t.to(p.dtype))
                loaded.add(k)
    if "lm_head.weight" not in loaded:
        if not getattr(cfg, "tie_word_embeddings", False):
            raise KeyError("lm_head.weight missing and the config does not tie embeddings")
        m.lm_head.weight = m.model.embed_tokens.weight
        loaded.add("lm_head.weight")
    # non-persistent buffers (rotary inverse frequencies) were created on meta: rebuild those modules on the GPU
    for name, mod in list(m.named_modules()):
        if any(b.is_meta for b in mod.buffers(recurse=False)) and hasattr(mod, "inv_freq"):
            with torch.device(DEV):
                new = type(mod)(config=mod.config)
            parent, _, cn = name.rpartition(".")
            setattr(m.get_submodule(parent) if parent else m, cn, new)
    if keep8:
        m.foveakv_weights = m.foveakv_weights.replace("dequantized to bf16 at load", "kept 8-bit; W8A16 GEMV decode")
    if not fp8 and os.environ.get("FOVEAKV_W8_COMPUTE", "dequant") == "dequant":
        # dequantize once at load into bf16 Linear weights (exactly the 8-bit values): on the Orin (sm_87)
        # torch._weight_int8pack_mm is ~5x slower than a bf16 GEMV and per-call dequantization slows prefill
        for n in w8:
            mod = m.get_submodule(n)
            lin = nn.Linear(mod.in_features, mod.out_features, bias=mod.bias is not None, device=DEV, dtype=torch.bfloat16)
            with torch.no_grad():
                lin.weight.copy_(mod.dequant())
                if mod.bias is not None:
                    lin.bias.copy_(mod.bias)
            lin.requires_grad_(False)
            parent, _, cn = n.rpartition(".")
            setattr(m.get_submodule(parent), cn, lin)
            del mod
        torch.cuda.empty_cache()
    left = [n for n, t in list(m.named_parameters()) + list(m.named_buffers()) if t.is_meta]
    assert not left, f"uninitialised tensors: {left[:10]}"
    return m.eval()


def load_stock_dequant(d, ref_dir):
    """Stock transformers model (from_pretrained of the released checkpoint ref_dir) with every quantized weight replaced
    by its int8 dequantization: the reference the runner's 16-bit-KV arm must reproduce."""
    from safetensors import safe_open
    from transformers import AutoConfig, AutoModelForCausalLM
    cfg = AutoConfig.from_pretrained(ref_dir)
    if getattr(cfg, "model_type", "") == "qwen3_5":
        from transformers import Qwen3_5ForCausalLM
        m = Qwen3_5ForCausalLM.from_pretrained(ref_dir, dtype=torch.bfloat16, device_map=DEV)
    elif is_interleaved_mistral(cfg):
        from transformers import MinistralForCausalLM
        m = MinistralForCausalLM.from_pretrained(ref_dir, config=as_ministral(cfg), dtype=torch.bfloat16, device_map=DEV)
    else:
        m = AutoModelForCausalLM.from_pretrained(ref_dir, dtype=torch.bfloat16, device_map=DEV)
    idx = json.load(open(os.path.join(d, "model.safetensors.index.json")))["weight_map"]
    with torch.no_grad():
        for f in sorted(set(idx.values())):
            with safe_open(os.path.join(d, f), "pt", device=DEV) as s:
                for k in s.keys():
                    if k.endswith(".qweight"):
                        base = k[: -len(".qweight")]
                        w = s.get_tensor(k).to(torch.bfloat16) * s.get_tensor(base + ".wscale")[:, None]
                        m.get_submodule(base).weight.copy_(w)
    return m.eval()
