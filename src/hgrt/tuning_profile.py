"""Atomic storage of a single tuning decision per user-selected file."""
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile


def read_choice(path, key, choices):
    if path is None:
        return None
    try:
        data = json.loads(Path(path).read_text())
        if data["key"] == key and type(data["index"]) is int and 0 <= data["index"] < len(choices):
            return choices[data["index"]]
    except (KeyError, TypeError, ValueError, OSError):
        pass
    return None


def write_choice(path, key, choices, layout):
    if path is None:
        return
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile("w", dir=path.parent, delete=False) as f:
        json.dump({"key": key, "index": choices.index(layout)}, f)
    try:
        os.replace(f.name, path)
    finally:
        Path(f.name).unlink(missing_ok=True)
