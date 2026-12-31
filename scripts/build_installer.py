"""Build a single-file installer from the two release wheels."""
import argparse
import hashlib
import json
from pathlib import Path
import zipfile


def build(directory, output):
    wheels = {}
    for package in ("hgrt", "sparsepage"):
        matches = list(directory.glob(package + "-*.whl"))
        if len(matches) != 1:
            raise ValueError(f"Expected one {package} wheel in {directory}")
        wheel = matches[0]
        with zipfile.ZipFile(wheel) as src:
            if src.testzip() or not any(n.endswith(".dist-info/METADATA") for n in src.namelist()):
                raise ValueError(f"Invalid wheel {wheel}")
        wheels[wheel.name] = wheel.read_bytes()
    version = next(iter(wheels)).split("-")[1]
    manifest = dict(version=version, files={n: hashlib.sha256(b).hexdigest() for n, b in wheels.items()})
    with zipfile.ZipFile(output, "x") as archive:
        archive.write(Path(__file__).with_name("install_bundle.py"), "__main__.py")
        archive.writestr("manifest.json", json.dumps(manifest))
        for name, data in wheels.items():
            archive.writestr(name, data)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    build(args.directory, args.output)
