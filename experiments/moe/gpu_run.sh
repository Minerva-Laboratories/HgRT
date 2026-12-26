#!/usr/bin/env bash
# One GPU job under the lock and gpu_watch, as unit mres-moe-<name> in mresearch.slice.
#   gpu_run.sh OUTDIR NAME MEM_MAX cmd...
set -euo pipefail
out=$1; name=$2; mem=$3; shift 3; mkdir -p "$out"
W=${GPU_WATCH:-$HOME/Desktop/qwen-harness/replay/gpu_watch.sh}
LOCK=/media/alex/EXT_DISK/GPU_LOCK_moe; UNIT=mres-moe-$name
[ -e ~/.cache/mresearch.hold ] || [ -e ~/.cache/mresearch.stayoff ] && { echo "hold/stayoff"; exit 1; }
[ -z "$(systemctl --user list-units 'mres-*' --state=active --no-legend --plain)" ] || { echo "another mres job"; exit 1; }
for l in /media/alex/EXT_DISK/GPU_LOCK_*; do
  [ -e "$l" ] || continue
  if [ "${l##*/}" = GPU_LOCK_godot ]; then flock -n "$l" true || { echo "godot holds the GPU"; exit 1; }
  else echo "GPU locked: $l"; exit 1; fi
done
( set -C; echo "moe-stream $name pid $$ $(date)" > "$LOCK" )
setsid "$W" "$out/watch" 600 $UNIT > "$out/watch.out" 2>&1 & WP=$!
cleanup() { kill -- -$WP 2>/dev/null || true; rm -f "$LOCK"; }
trap cleanup EXIT
: > "$out/$name.log"
systemd-run --user --wait --collect -q --slice=mresearch.slice --unit=$UNIT -p Nice=10 -p MemoryMax=$mem -p MemorySwapMax=0 \
  -p RuntimeMaxSec=600 -p WorkingDirectory="$PWD" -p StandardOutput=file:"$out/$name.log" -p StandardError=inherit \
  -E PYTHONPATH="$PWD/src" -E HGRT_CUDA_SYNC=blocking -E OMP_NUM_THREADS=1 -E PYTHONUNBUFFERED=1 \
  -E PYTHONDONTWRITEBYTECODE=1 -E PATH="$PATH" "$@" || echo "unit failed"
cat "$out/$name.log"
echo "kernel GPU error lines: $(journalctl -k --since '-10 min' --no-pager | grep -ciE 'Xid|NVRM|fallen' || true)"
[ -s "$out/watch/verdict.log" ] && cat "$out/watch/verdict.log" || true
