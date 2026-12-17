"""Generate RULER data with NVIDIA's official generator (RULER scripts/data/prepare.py, unmodified) for Mercurius.

    python experiments/mercurius05/ruler_prepare.py --length 262144 --samples 4 --out DIR [--tasks niah_single_1 ...]

RULER has no template for Qwen-style chat models, so one is registered here before prepare.py runs: "qwen-chat" = the
checkpoint's own chat template (tokenizer.apply_chat_template, enable_thinking=False) around RULER's task template,
followed by RULER's answer prefix (prepare.py appends it for every model). "base" (RULER's raw template) is the other
choice. Everything else (task configs synthetic.yaml, haystacks, seeds, length fitting with the model's tokenizer,
tokens_to_generate) is RULER's. The generator scripts run as subprocesses with `python` = this interpreter (PATH).
Needs nltk (3.9.1), wonderwords, tenacity, pyyaml (e.g. pip install --target DIR, then PYTHONPATH=DIR).
"""
import argparse
import os
import runpy
import sys

RULER = "/media/alex/EXT_DISK/bench-data/ruler/scripts"
TASKS = ["niah_single_1", "niah_single_2", "niah_single_3", "niah_multikey_1", "niah_multikey_2", "niah_multikey_3",
         "niah_multivalue", "niah_multiquery", "vt", "cwe", "fwe", "qa_1", "qa_2"]
NIAH = [t for t in TASKS if t.startswith("niah")]

ap = argparse.ArgumentParser()
ap.add_argument("--length", type=int, required=True, help="RULER max_seq_length (input + tokens to generate)")
ap.add_argument("--samples", type=int, required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--tasks", nargs="*", default=None, help="default: the 13 RULER tasks; 'niah' = the 8 NIAH tasks")
ap.add_argument("--template", default="qwen-chat", choices=["qwen-chat", "base"])
ap.add_argument("--tokenizer", default=os.environ.get("HGRT_MERCURIUS05", "/home/alex/Desktop/Models/Mercurius-0.5-4B-Preview"))
ap.add_argument("--ruler", default=RULER)
ap.add_argument("--seed", type=int, default=42)
a = ap.parse_args()
tasks = TASKS if not a.tasks else NIAH if a.tasks == ["niah"] else a.tasks

os.environ["PATH"] = os.path.dirname(sys.executable) + os.pathsep + os.environ["PATH"]   # `python` in prepare.py's calls
os.environ["PYTHONPATH"] = os.pathsep.join(p for p in sys.path if p)
sys.path.insert(0, os.path.join(a.ruler, "data"))
import template                                                                        # noqa: E402  RULER's template.py
from transformers import AutoTokenizer                                                 # noqa: E402

chat = AutoTokenizer.from_pretrained(a.tokenizer).apply_chat_template(
    [{"role": "user", "content": "{task_template}"}], tokenize=False, add_generation_prompt=True, enable_thinking=False)
template.Templates["qwen-chat"] = chat
for task in tasks:
    sys.argv = ["prepare.py", "--save_dir", a.out, "--benchmark", "synthetic", "--task", task, "--subset", "validation",
                "--tokenizer_path", a.tokenizer, "--tokenizer_type", "hf", "--max_seq_length", str(a.length),
                "--num_samples", str(a.samples), "--random_seed", str(a.seed), "--model_template_type", a.template]
    cwd = os.getcwd()
    os.chdir(os.path.join(a.ruler, "data"))
    try:
        runpy.run_path(os.path.join(a.ruler, "data", "prepare.py"), run_name="__main__")
    finally:
        os.chdir(cwd)
    f = os.path.join(a.out, task, "validation.jsonl")
    n = sum(1 for _ in open(f)) if os.path.exists(f) else 0
    print(f"{task}: {n} samples -> {f}", flush=True)
    if n != a.samples:
        raise SystemExit(f"{task}: expected {a.samples} samples, got {n}")
