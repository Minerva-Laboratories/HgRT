"""Checks used by both the release installer and the hgrt command."""
import os
from pathlib import Path
import shutil
import sys


def check(build=False):
    from . import __version__, cuda_sched, deps
    if build:
        try:
            cuda_sched.apply()
        except (RuntimeError, OSError) as exc:
            raise SystemExit(f"CUDA driver unavailable ({exc}). Check the NVIDIA driver or use --skip-build.")
    import torch
    import sparsepage
    from sparsepage import PageStage
    from .generic.adapters import Runner
    from .moe.engine import MoeConfig
    from .pipeline import Pipeline

    codec = deps.foveakv_gpu()
    print(f"HgRT {__version__}, SparsePage {sparsepage.__version__}, FoveaKV {codec.CODEC}, torch {torch.__version__}")
    if not build:
        print("Import check passed. Run hgrt doctor --build to prepare CUDA.")
        return
    if not torch.cuda.is_available():
        raise SystemExit("CUDA is unavailable. Check the NVIDIA driver and CUDA PyTorch installation.")
    # A console script can be called by its absolute path without activating its environment.
    os.environ["PATH"] = str(Path(sys.executable).parent) + os.pathsep + os.environ.get("PATH", "")
    from torch.utils.cpp_extension import CUDA_HOME
    if not CUDA_HOME or not (Path(CUDA_HOME) / "bin/nvcc").is_file():
        raise SystemExit("Install the CUDA toolkit and set CUDA_HOME to its root, then rerun hgrt doctor --build.")
    for program in ("ninja", os.environ.get("CXX", "c++")):
        if not shutil.which(program):
            raise SystemExit(f"Missing build tool {program}. Install it and rerun hgrt doctor --build.")
    os.environ.setdefault("MAX_JOBS", "1")
    from .kernels import ops
    from .nested_cuda import extension
    from .generic.weights import w8ext
    from sparsepage.ext import ext, host_ext
    for name, load in (("HgRT", ops), ("W8", w8ext), ("SparsePage", lambda: ext(codec.D)),
                       ("host staging", host_ext), ("FoveaKV", codec.ext), ("nested refinement", extension)):
        print(f"Preparing {name} on {torch.cuda.get_device_name()}...", flush=True)
        load()
    torch.cuda.synchronize()
    print(f"CUDA extensions ready for head width {codec.D} and group size {codec.G}.")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--build", action="store_true")
    check(parser.parse_args().build)
