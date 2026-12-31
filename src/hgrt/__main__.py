"""HgRT command line."""
import argparse


def main():
    ap = argparse.ArgumentParser(prog="hgrt")
    sub = ap.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("generate")
    g.add_argument("--prompt", required=True)
    g.add_argument("--model", required=True, help="local quantized model directory")
    g.add_argument("--decode", default="glance20")
    g.add_argument("--max-new", type=int, default=64)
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
    elif a.cmd == "doctor":
        from .doctor import check
        check(a.build)
    elif a.cmd == "receipt":
        from .receipt import main as receipt
        receipt(a)


if __name__ == "__main__":
    main()
