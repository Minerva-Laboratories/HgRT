"""Weight sources of the teacher prefill. A source gives, per layer, a dict of host tensors (stage) and turns it into
device tensors once (materialize): matrices in the compute dtype, norm / conv / decay vectors in fp32. LayerFeeder
stages layer l + 1 on a background thread while layer l computes.

Layer dict keys: ln1, ln2 (1 + weight); attention: q, k, v, o, qn, kn (1 + weight); GDN: qkv, z, b, a, conv
(conv_dim, K), negA (= -exp(A_log)), dt_bias, gn, out; MoE: router (E, H), gu (E, 2 I, H), down (E, H, I), sh_gate, sh_up, sh_down,
sh_g (1, H)."""
import threading

import torch

F32 = ("ln1", "ln2", "qn", "kn", "conv", "negA", "dt_bias", "gn")
PLUS1 = ("ln1", "ln2", "qn", "kn")


def text_config(cfg):
    """the fields the engine reads, from an HF config (or its text_config) or a dict."""
    c = cfg.get("text_config", cfg) if isinstance(cfg, dict) else getattr(cfg, "text_config", cfg)
    g = (lambda k, d=None: c.get(k, d)) if isinstance(c, dict) else (lambda k, d=None: getattr(c, k, d))
    rp = dict(g("rope_parameters"))
    hd = g("head_dim")
    return dict(H=g("hidden_size"), L=g("num_hidden_layers"), types=list(g("layer_types")), Hq=g("num_attention_heads"),
                Hkv=g("num_key_value_heads"), hd=hd, eps=g("rms_norm_eps"), V=g("vocab_size"),
                nk=g("linear_num_key_heads"), nv=g("linear_num_value_heads"), dk=g("linear_key_head_dim"),
                dv=g("linear_value_head_dim"), E=g("num_experts"), top_k=g("num_experts_per_tok"),
                n_ctx=g("max_position_embeddings"), theta=float(rp["rope_theta"]),
                rot=int(hd * rp.get("partial_rotary_factor", 1.0)), rope=rp)


class HFWeights:
    """weights of a loaded transformers Qwen3_5Moe* model (tests, and any HF-layout checkpoint)."""

    def __init__(self, hf_model):
        m = hf_model
        self.cfg = text_config(m.config)
        tm = m.model
        tm = getattr(tm, "language_model", tm)
        self.tm, self.head = tm, m.get_output_embeddings().weight
        self.L = self.cfg["L"]

    def stage(self, i):
        lay = self.tm.layers[i]
        d = dict(ln1=lay.input_layernorm.weight, ln2=lay.post_attention_layernorm.weight)
        if self.cfg["types"][i] == "full_attention":
            a = lay.self_attn
            d.update(q=a.q_proj.weight, k=a.k_proj.weight, v=a.v_proj.weight, o=a.o_proj.weight, qn=a.q_norm.weight,
                     kn=a.k_norm.weight)
        else:
            la = lay.linear_attn
            d.update(qkv=la.in_proj_qkv.weight, z=la.in_proj_z.weight, b=la.in_proj_b.weight, a=la.in_proj_a.weight,
                     conv=la.conv1d.weight.squeeze(1), negA=-la.A_log.float().exp(), dt_bias=la.dt_bias, gn=la.norm.weight,
                     out=la.out_proj.weight)
        mlp = lay.mlp
        d.update(router=mlp.gate.weight, gu=mlp.experts.gate_up_proj, down=mlp.experts.down_proj,
                 sh_gate=mlp.shared_expert.gate_proj.weight, sh_up=mlp.shared_expert.up_proj.weight,
                 sh_down=mlp.shared_expert.down_proj.weight, sh_g=mlp.shared_expert_gate.weight)
        return {k: v.detach() for k, v in d.items()}

    def materialize(self, staged, device, cdt):
        out = {}
        for k, v in staged.items():
            t = v.to(device, torch.float32 if k in F32 else cdt, non_blocking=True)
            out[k] = 1 + t if k in PLUS1 else t
        return out

    def embed(self, ids, device, cdt):
        return self.tm.embed_tokens.weight.detach()[ids.cpu()].to(device, cdt)

    def final_norm(self, device):
        return 1 + self.tm.norm.weight.detach().to(device, torch.float32)

    def lm_head(self, device, cdt):
        return self.head.detach().to(device, cdt)


class LayerFeeder:
    """for i in feeder: the layer's device weights; layer i + 1 is staged on the host by a thread meanwhile, and the
    previous layer's device weights are dropped before the next are materialised."""

    def __init__(self, source, device, cdt, overlap=True, start=0):
        self.src, self.device, self.cdt, self.overlap, self.start = source, device, cdt, overlap, start

    def __iter__(self):
        L, nxt, th = self.src.L, {}, None

        def stage(i):
            nxt[i] = self.src.stage(i)
        stage(self.start)
        for i in range(self.start, L):
            if th is not None:
                th.join()
            staged = nxt.pop(i)
            th = None
            if i + 1 < L:
                if self.overlap:
                    th = threading.Thread(target=stage, args=(i + 1,), daemon=True)
                    th.start()
                else:
                    stage(i + 1)
            W = self.src.materialize(staged, self.device, self.cdt)
            del staged
            yield i, W
            del W
            if torch.device(self.device).type == "cuda":
                torch.cuda.empty_cache()
