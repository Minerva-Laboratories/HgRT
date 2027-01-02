"""HgRT command line."""
import argparse


def chat(a):
    """a conversation with the Mercurius-0.5 engine of hgrt.metal; every turn processes only its new tokens."""
    import os
    from transformers import AutoTokenizer
    from .metal import MetalEngine
    tok = AutoTokenizer.from_pretrained(a.ckpt)
    e = MetalEngine(a.ckpt, Tmax=a.tmax, kv=a.kv, glance=False if a.no_glance else None)
    ids, resumed = [], a.state and os.path.exists(os.path.join(a.state, "manifest.json"))
    if resumed:
        e.load_state(a.state)
        ids = e.tokens + [tok.eos_token_id] * (e.tokens[-1] != tok.eos_token_id)
    while True:
        try:
            text = input("> ")
        except (EOFError, KeyboardInterrupt):
            break
        turn = tok.apply_chat_template([{"role": "user", "content": text}], add_generation_prompt=True, tokenize=False,
                                       enable_thinking=False)
        ids = ids + tok(("\n" if ids else "") + turn).input_ids
        out, shown = [], 0

        def show(new):
            nonlocal shown
            out.extend(new)
            s = tok.decode(out, skip_special_tokens=True)
            if not s.endswith("\ufffd"):                             # an incomplete character waits for its next token
                print(s[shown:], end="", flush=True)
                shown = len(s)
        new, stats = e.generate(ids, min(a.max_new, a.tmax - len(ids)), eos=tok.eos_token_id, stream=show)
        print(f"\n[{stats['prefilled']} new prompt tokens in {stats['prefill_s']:.2f} s, {stats['ms_per_token']:.1f} ms per token]")
        ids = ids + new + ([] if new[-1] == tok.eos_token_id else [tok.eos_token_id])
    if a.state and e.tokens:
        e.save_state(a.state)


def main():
    ap = argparse.ArgumentParser(prog="hgrt")
    sub = ap.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("generate")
    g.add_argument("--prompt", required=True)
    g.add_argument("--model", required=True, help="local quantized model directory")
    g.add_argument("--decode", default="glance20")
    g.add_argument("--max-new", type=int, default=64)
    c = sub.add_parser("chat", help="Mercurius-0.5 on Apple Silicon")
    c.add_argument("--ckpt", required=True, help="mercurius-packed-v1 checkpoint directory")
    c.add_argument("--kv", default="foveakv", choices=["foveakv", "exact"])
    c.add_argument("--no-glance", action="store_true")
    c.add_argument("--state", default=None, help="directory: resume the conversation saved there, and save it at the end")
    c.add_argument("--tmax", type=int, default=8192)
    c.add_argument("--max-new", type=int, default=1024)
    d = sub.add_parser("doctor", help="verify the runtime and optionally compile CUDA extensions")
    d.add_argument("--build", action="store_true")
    r = sub.add_parser("receipt")
    r.add_argument("records", nargs="?", default=None,
                   help="JSONL run records (default: the local run log written with HGRT_RECORD=1); the last one by default")
    r.add_argument("--index", type=int, default=None)
    r.add_argument("--model", default=None, help="model name, when the record has none")
    r.add_argument("--gpu-total-mib", type=float, default=None, help="GPU memory size, for the memory bar")
    r.add_argument("--svg", default=None)
    r.add_argument("--png", default=None)
    a = ap.parse_args()
    if a.cmd == "generate":
        import os
        os.environ.setdefault("FOVEAKV_W8_COMPUTE", "w8")
        from .pipeline import Pipeline
        print(Pipeline(a.model).generate(a.prompt, a.max_new, a.decode))
    elif a.cmd == "chat":
        chat(a)
    elif a.cmd == "doctor":
        from .doctor import check
        check(a.build)
    elif a.cmd == "receipt":
        from .receipt import main as receipt
        receipt(a)


if __name__ == "__main__":
    main()
