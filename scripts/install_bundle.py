"""Entry point inside the downloadable, self-contained HgRT installer."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
import tempfile
import zipfile


def unpack(archive, dest):
    with zipfile.ZipFile(archive) as bundle:
        manifest = json.loads(bundle.read("manifest.json"))
        wheels = []
        for name, expected in manifest["files"].items():
            if Path(name).name != name or not name.endswith(".whl"):
                raise ValueError("Invalid wheel name")
            data = bundle.read(name)
            if hashlib.sha256(data).hexdigest() != expected:
                raise ValueError(f"Checksum mismatch for {name}")
            path = dest / name
            path.write_bytes(data)
            wheels.append(str(path))
        return manifest["version"], wheels


def install(args, version, wheels):
    uv = shutil.which("uv")
    if args.current:
        if sys.prefix == sys.base_prefix:
            raise ValueError("--current requires an active virtual environment")
        python = Path(sys.executable)
    else:
        root = args.prefix or Path.home() / ".local" / "share" / "hgrt" / version
        root = root.expanduser().absolute()
        python = root / "bin" / "python"
        if not (root / "pyvenv.cfg").is_file():
            if root.exists() and any(root.iterdir()):
                raise ValueError(f"Refusing to replace files in {root}. Choose an empty --prefix.")
            cmd = ([uv, "venv", "--python", sys.executable] if uv else
                   [sys.executable, "-m", "venv"])
            subprocess.run([*cmd, str(root)], check=True)
    env = os.environ.copy()
    env.pop("PYTHONPATH", None)
    env.pop("PYTHONHOME", None)
    env["PATH"] = str(python.parent) + os.pathsep + env.get("PATH", "")
    env["VIRTUAL_ENV"] = str(python.parent.parent)
    env.setdefault("MAX_JOBS", "1")
    cmd = ([uv, "pip", "install", "--python", str(python)] if uv else
           [str(python), "-m", "pip", "install"])
    if uv and not args.offline and not args.no_deps and "UV_TORCH_BACKEND" not in env:
        help_text = subprocess.run([uv, "pip", "install", "--help"], text=True,
                                   check=True, capture_output=True).stdout
        if "--torch-backend" in help_text:
            cmd.append("--torch-backend=auto")
    if args.offline:
        cmd.append("--no-index")
    if args.no_deps:
        cmd.append("--no-deps")
    if args.fla:
        wheels = [f"{wheel}[linear]" if Path(wheel).name.startswith("hgrt-") else wheel
                  for wheel in wheels]
    print(f"Installing HgRT {version} in {python.parent.parent}", flush=True)
    subprocess.run(cmd + wheels, check=True, env=env)
    check = [str(python), "-I", "-m", "hgrt.doctor"]
    if not args.skip_build:
        check.append("--build")
    subprocess.run(check, check=True, env=env)
    print(f"Run {shlex.quote(str(python.parent / 'hgrt'))} --help")


def main():
    parser = argparse.ArgumentParser(description="Install the matched HgRT stack and prepare CUDA kernels.")
    where = parser.add_mutually_exclusive_group()
    where.add_argument("--prefix", type=Path, help="choose a virtual environment directory")
    where.add_argument("--current", action="store_true", help="install into the invoking virtual environment")
    parser.add_argument("--fla", action="store_true", help="install Flash Linear Attention for CUDA hybrid models")
    parser.add_argument("--skip-build", action="store_true", help="defer CUDA compilation until first use")
    parser.add_argument("--no-deps", action="store_true", help="use existing third-party dependencies")
    parser.add_argument("--offline", action="store_true", help="disable package indexes")
    parser.add_argument("--verify-only", action="store_true", help="check bundled wheels without installing")
    args = parser.parse_args()
    if args.fla and args.no_deps:
        parser.error("--fla requires installing dependencies")
    if sys.version_info < (3, 12) or sys.platform != "linux":
        parser.error("HgRT requires Linux and Python 3.12 or later.")
    try:
        with tempfile.TemporaryDirectory() as tmp:
            version, wheels = unpack(sys.argv[0], Path(tmp))
            print(f"Verified {len(wheels)} bundled wheels for HgRT {version}.", flush=True)
            if not args.verify_only:
                install(args, version, wheels)
    except (ValueError, OSError, zipfile.BadZipFile, KeyError, subprocess.CalledProcessError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
