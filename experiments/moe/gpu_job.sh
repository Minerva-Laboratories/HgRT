#!/usr/bin/env bash
# One GPU job under GPU_LOCK_moehgrt and gpu_watch, as unit mres-moehgrt-<name> in mresearch.slice.
#   gpu_job.sh NAME cmd...      (waits for the locks; log in $OUT/NAME.log)
set -uo pipefail
name=$1; shift
OUT=${OUT:-/media/alex/EXT_DISK/moe_hgrt}; mkdir -p "$OUT/$name.watch"
W=/home/alex/Desktop/qwen-harness/replay/gpu_watch.sh
LOCK=${LOCK:-/media/alex/EXT_DISK/GPU_LOCK_moehgrt}; UNIT=${UNITP:-mres-moehgrt}-$name
ROOT=$(cd "$(dirname "$(readlink -f "$0")")/../.." && pwd)
k10=$(grep -l k10temp /sys/class/hwmon/hwmon*/name | head -1); k10=${k10%name}temp1_input
free() {
  pgrep -x cc1plus >/dev/null && return 1                       # a parallel build next to a GPU job overheats the CPU
  (( $(cat $k10) < ${CPUMAX:-78000} )) || return 1
  [ -e ~/.cache/mresearch.hold ] || [ -e ~/.cache/mresearch.stayoff ] && return 1
  for l in /media/alex/EXT_DISK/GPU_LOCK_*; do
    [ -e "$l" ] || continue
    if [ "${l##*/}" = GPU_LOCK_godot ]; then flock -n "$l" true || return 1; else return 1; fi
  done
  (( $(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits) < 600 )) || return 1
  (( $(awk '/MemAvailable/{print $2}' /proc/meminfo) > 4000000 ))
}
end=$(( $(date +%s) + ${WAITMAX:-1200} ))
while :; do
  if free && ( set -C; echo "$UNIT $$ $(date)" > "$LOCK" ) 2>/dev/null; then break; fi
  (( $(date +%s) > end )) && { echo "GPU never free"; exit 75; }
  sleep 10
done
rm -f "$OUT/$name.watch/verdict.log" "$OUT/$name.watch/stalled"
/home/alex/venvs/gen/bin/python "$ROOT/experiments/moe/lockguard.py" "$OUT/build/*" "$ROOT/third_party/foveakv_v2/gpu/build/*" \
  "/media/alex/EXT_DISK/moe_opt/cache/torch_extensions/*" "$HOME/.cache/hgrt/*" || { rm -f "$LOCK"; echo "STALE BUILD LOCK: stopping"; exit 3; }
setsid "$W" "$OUT/$name.watch" 0 $UNIT > "$OUT/$name.watch/watch.out" 2>&1 & WP=$!
cleanup() { systemctl --user stop $UNIT 2>/dev/null || true; kill -- -$WP 2>/dev/null || true; kill ${CU:-} ${SW:-} 2>/dev/null || true; rm -f "$LOCK"; }
trap cleanup EXIT
systemctl --user reset-failed $UNIT 2>/dev/null || true
t0=$(date +%s)
( cg=/sys/fs/cgroup/user.slice/user-$(id -u).slice/user@$(id -u).service/mresearch.slice/$UNIT.service
  while sleep 2; do                                              # per 2 s: Tctl, this job's CPU (cores), whole machine busy (cores)
    u=$(awk '/usage_usec/{print $2}' $cg/cpu.stat 2>/dev/null || echo 0); read -r _ a b c d e f g h _ < /proc/stat
    echo "$(date +%T) $(cat $k10) $u $((a+b+c+e+f+g+h)) $((a+b+c+d+e+f+g+h))"
  done ) > "$OUT/$name.watch/cpu_use.log" 2>&1 & CU=$!
( stall=${STALL:-600}; last=-1; since=$(date +%s)                # stall watchdog: the job's CPU time must advance 1 s
  cg=/sys/fs/cgroup/user.slice/user-$(id -u).slice/user@$(id -u).service/mresearch.slice/$UNIT.service   # per $stall s
  while sleep 30; do
    u=$(awk '/usage_usec/{print $2}' $cg/cpu.stat 2>/dev/null) || continue; [ -n "$u" ] || continue
    if (( last < 0 || u - last >= 1000000 )); then last=$u; since=$(date +%s); continue; fi
    if (( $(date +%s) - since >= stall )); then
      echo "STALLED: no CPU progress for ${stall}s $(date)" | tee "$OUT/$name.watch/stalled"
      systemctl --user kill -s USR1 $UNIT; sleep 10; systemctl --user stop $UNIT; break
    fi
  done ) & SW=$!
systemd-run --user --wait --collect -q --slice=mresearch.slice --unit=$UNIT -p Nice=19 -p IOSchedulingClass=idle \
  -p MemorySwapMax=0 -p MemoryMax=${MEM:-8G} -p CPUQuota=${CPUQ:-600%} -p RuntimeMaxSec=${RT:-1200} -p WorkingDirectory="$ROOT" \
  -p StandardOutput=truncate:"$OUT/$name.log" -p StandardError=truncate:"$OUT/$name.err" \
  -E PYTHONPATH="$ROOT/experiments/moe/loud:$ROOT/src${XPATH:+:$XPATH}" -E HGRT_CUDA_SYNC=blocking -E OMP_NUM_THREADS=1 -E MKL_NUM_THREADS=1 -E PYTHONUNBUFFERED=1 \
  -E PYTHONDONTWRITEBYTECODE=1 -E HGRT_BUILD_DIR="$OUT/build" -E MAX_JOBS=6 -E CC=/usr/bin/gcc -E CXX=/usr/bin/g++ -E TOKENIZERS_PARALLELISM=false \
  -E PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True -E TRITON_CACHE_DIR=/media/alex/EXT_DISK/moe_opt/cache/triton -E TORCH_EXTENSIONS_DIR=/media/alex/EXT_DISK/moe_opt/cache/torch_extensions -E HGRT_VRAM_TRACE=${HGRT_VRAM_TRACE:-0} \
  -E PATH=/home/alex/venvs/gen/bin:/usr/local/cuda/bin:/usr/local/bin:/usr/bin:/bin "$@"
rc=$?
kill $SW 2>/dev/null
[ -e "$OUT/$name.watch/stalled" ] && { cat "$OUT/$name.watch/stalled"; rc=97; }
if [ -e ~/.cache/mresearch.hold ] && (( $(stat -c %Y ~/.cache/mresearch.hold) >= t0 )); then
  echo "ENDED BY THE GOVERNOR: $(cat ~/.cache/mresearch.hold)"; rc=98            # a stopped unit reports success
fi
echo "rc=$rc wall=$(( $(date +%s) - t0 ))s"; tail -n ${TAIL:-40} "$OUT/$name.log"; (( rc )) && tail -30 "$OUT/$name.err"
cat "$OUT/$name.watch/verdict.log" 2>/dev/null
echo "kernel GPU error lines: $(journalctl -k --since "@$t0" --no-pager | grep -ciE 'Xid|NVRM|fallen' || true)"
exit $rc
