#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
git submodule update --init third_party/sparsepage
python3 -m pip install -e third_party/sparsepage -e '.[test]'
python3 -m hgrt doctor --build
