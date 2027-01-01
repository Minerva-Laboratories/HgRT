#!/usr/bin/env bash
set -euo pipefail
case "$PACKAGE" in
  sparsepage|hgrt) ;;
  *) exit 2 ;;
esac
mkdir dist
base=https://github.com/Minerva-Laboratories/HgRT/releases/download/v0.4.0rc5
while read -r digest file; do
    curl -fsSL --retry 3 "$base/$file" -o "$file"
done < scripts/release/rc5.sha256
sha256sum -c scripts/release/rc5.sha256
if [[ "$PACKAGE" == hgrt ]]; then
    python -m pip download --no-deps --only-binary=:all: --no-cache-dir \
        --index-url https://pypi.org/simple --dest dependency sparsepage==0.3.0rc3
    cmp sparsepage-*.whl dependency/sparsepage-*.whl
fi
mv "$PACKAGE"-*.whl dist/
python -m pip install twine
python -m twine check --strict dist/*.whl
