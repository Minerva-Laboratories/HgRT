#!/bin/bash
# Teacher prefill on the shared workstation (RTX 5080 16 GB): one detached job with the machine's limits and the
# auto-pause watcher for the other users' GPU memory (the convention of mercurius-az-ul scripts/ws/run_ws.sh).
# PREPARED, NOT RUN: start it only with approval for the machine and the time window.
#
#   nohup setsid scripts/ws/run_teacher_ws.sh NAME MODE -- <args incl. --out DIR ...> > /dev/null 2>&1 < /dev/null &
#
# MODE  check      python -m hgrt.teacher.gguf --check $TEACHER_GGUF $TEACHER_CONFIG   (first step on a new file; no GPU)
#       targets    python -m hgrt.teacher            --ids windows.pt --out DIR [--kind ...] [--kv ...] [--glance ...]
#       exactness  scripts/teacher_exactness.py      --ids long.pt --out DIR [--lengths ...]
#       needle     scripts/teacher_needle.py         --tokenizer DIR --haystack text.txt --out DIR [--tokens 1000000]
# --gguf / --config / --mem-gb are added here. Writes $TEACHER_LOGS/NAME.log (launcher + job output), NAME.smi (GPU /
# RAM samples every WS_CHECK_S seconds) and NAME.done (final exit code).
#
# Limits: systemd-run scope MemoryMax=$WS_HOST_GB (20G), no swap, nice 15, idle I/O class; GPU cap $WS_GPU_GB (12.5)
# through torch's per-process memory fraction (--mem-gb).
# Auto-pause (WS_PAUSE_OTHERS_GB, default 6; 0 = off; mode targets only): when the other processes' GPU memory
# exceeds the threshold the watcher touches <out>/PAUSE; the job stops before its next layer (at most one layer over
# the pack: seconds to a few minutes), saves the pack's state and exits 3. When the others have been below the
# threshold for WS_RESUME_CHECKS checks (6 = 3 minutes) PAUSE moves to PAUSE.done and the job is relaunched with
# --resume (at most WS_MAX_RESUMES times). A PAUSE written by a person (PAUSE.manual next to it) is never lifted.
set -u
NAME=$1; MODE=$2; shift 2; [ "${1:-}" = "--" ] && shift
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${WS_ENV:-$HERE/env.sh}"
: "${WS_HOST_GB:=20}" "${WS_GPU_GB:=12.5}" "${WS_PAUSE_OTHERS_GB:=6}" "${WS_CHECK_S:=30}" "${WS_RESUME_CHECKS:=6}"
: "${WS_MAX_RESUMES:=20}"
mkdir -p "$TEACHER_LOGS" "$TMPDIR" "$TRITON_CACHE_DIR" "$HF_HOME" "$XDG_CACHE_HOME"
LOG=$TEACHER_LOGS/$NAME.log; SMI=$TEACHER_LOGS/$NAME.smi
cd "$HGRT_REPO"
export PYTHONPATH="$HGRT_REPO/src${PYTHONPATH:+:$PYTHONPATH}"
SRC=(--gguf "$TEACHER_GGUF" --config "$TEACHER_CONFIG" --mem-gb "$WS_GPU_GB")
case "$MODE" in
    check)     CMD=(-m hgrt.teacher.gguf --check "$TEACHER_GGUF" "$TEACHER_CONFIG"); WS_PAUSE_OTHERS_GB=0 ;;
    targets)   CMD=(-m hgrt.teacher "${SRC[@]}") ;;
    exactness) CMD=(scripts/teacher_exactness.py "${SRC[@]}"); WS_PAUSE_OTHERS_GB=0 ;;
    needle)    CMD=(scripts/teacher_needle.py "${SRC[@]}"); WS_PAUSE_OTHERS_GB=0 ;;
    *) echo "run_teacher_ws.sh: MODE check | targets | exactness | needle" >&2; exit 2 ;;
esac
OUT=""; prev=""
for x in "$@"; do [ "$prev" = "--out" ] && OUT=$x; prev=$x; done
[ "$MODE" = check ] || [ -n "$OUT" ] || { echo "run_teacher_ws.sh: the command needs --out" >&2; exit 2; }
[ -n "$OUT" ] && mkdir -p "$OUT"

others_mib() {   # GPU memory used by everything except the process tree of $1, MiB
    local total ours pids
    total=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)
    pids=" $(pgrep -g "$(ps -o pgid= "$1" | tr -d ' ')" | tr '\n' ' ') "
    ours=$(nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader,nounits |
           awk -F', ' -v p="$pids" 'index(p, " "$1" ") {s += $2} END {print s + 0}')
    echo $(( total - ours ))
}

log() { echo "[run_teacher_ws $(date -Is)] $*" >> "$LOG"; }
{ echo "== $(date -Is) $NAME $MODE (hgrt $(git rev-parse --short HEAD 2>/dev/null))";
  nvidia-smi --query-gpu=memory.used,memory.total,utilization.gpu --format=csv,noheader;
  nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader; free -g | sed -n 2p; } >> "$LOG"
thr=$(( WS_PAUSE_OTHERS_GB * 1024 ))
args=("$@"); resumes=0
while true; do
    setsid systemd-run --user --scope -q -p MemoryMax=${WS_HOST_GB}G -p MemorySwapMax=0 nice -n 15 ionice -c3 \
        "$TEACHER_PY" "${CMD[@]}" "${args[@]}" >> "$LOG" 2>&1 &
    JOB=$!
    log "job pid $JOB: ${CMD[*]} ${args[*]}"
    while kill -0 $JOB 2>/dev/null; do
        o=$(others_mib $JOB)
        echo "smi $(date +%T) used $(nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader) others ${o} MiB avail $(free -g | awk 'NR==2{print $7}') GiB" >> "$SMI"
        if [ "$thr" -gt 0 ] && [ "$o" -gt "$thr" ] && [ ! -e "$OUT/PAUSE" ]; then
            touch "$OUT/PAUSE"; log "others use $o MiB > $thr MiB: wrote $OUT/PAUSE"
        fi
        sleep "$WS_CHECK_S"
    done
    wait $JOB; RC=$?
    log "job exit $RC"
    if [ "$RC" = 3 ] && [ -e "$OUT/PAUSE" ] && [ ! -e "$OUT/PAUSE.manual" ] && [ "$thr" -gt 0 ] \
            && [ "$resumes" -lt "$WS_MAX_RESUMES" ]; then
        ok=0
        while [ "$ok" -lt "$WS_RESUME_CHECKS" ]; do
            sleep "$WS_CHECK_S"
            o=$(( $(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1) ))
            if [ "$o" -le "$thr" ]; then ok=$((ok + 1)); else ok=0; fi
        done
        mv "$OUT/PAUSE" "$OUT/PAUSE.done"; resumes=$((resumes + 1))
        log "others at $o MiB <= $thr MiB for $WS_RESUME_CHECKS checks: resuming ($resumes)"
        case " ${args[*]} " in *" --resume "*) ;; *) args+=(--resume) ;; esac
        continue
    fi
    break
done
echo "exit $RC $(date -Is)" >> "$LOG"
echo "$RC" > "$TEACHER_LOGS/$NAME.done"
