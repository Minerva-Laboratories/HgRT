#!/usr/bin/env bash
# Stock llama.cpp on Qwen3.6-35B-A3B with experts in mmap'd host memory: one GPU window, several arms.
# Needs the user's OK.  Takes the GPU lock, runs gpu_watch (90 C CPU stop, kernel Xid stop), and runs each arm
# as unit mres-moe-llama in mresearch.slice.
#   gpu_baseline.sh OUTDIR ARM...      ARM = NCMOE:CACHE   (CACHE = off or the --moe-cache MiB)
set -euo pipefail
out=$1; shift; mkdir -p "$out"
HERE=$(dirname "$(readlink -f "$0")")
M=${HGRT_MOE_GGUF:-$HOME/models-nvme/Qwen3.6-35B-A3B-UD-Q4_K_M.gguf}
B=${LLAMA_BIN:-/media/alex/EXT_DISK/builds/llama-mercurius/bin}
W=${GPU_WATCH:-$HOME/Desktop/qwen-harness/replay/gpu_watch.sh}
LOCK=/media/alex/EXT_DISK/GPU_LOCK_moe
N=200; UNIT=mres-moe-llama
T=/home/alex/Desktop/FoveaKV-paper-work/data/long_texts/pg19_262144
[ -e ~/.cache/mresearch.hold ] || [ -e ~/.cache/mresearch.stayoff ] && { echo "hold/stayoff"; exit 1; }
[ -z "$(systemctl --user list-units 'mres-*' --state=active --no-legend --plain)" ] || { echo "another mres job"; exit 1; }
for l in /media/alex/EXT_DISK/GPU_LOCK_*; do
  [ -e "$l" ] || continue
  if [ "${l##*/}" = GPU_LOCK_godot ]; then flock -n "$l" true || { echo "godot holds the GPU"; exit 1; }
  else echo "GPU locked: $l"; exit 1; fi
done
( set -C; echo "moe-stream llama.cpp baseline pid $$ $(date)" > "$LOCK" )
"$W" "$out/watch" 1150 $UNIT > "$out/watch.out" 2>&1 & WP=$!
cleanup() { systemctl --user stop $UNIT 2>/dev/null || true
            local kids; kids=$(pgrep -P $WP || true); kill $WP $kids 2>/dev/null || true; rm -f "$LOCK"; }
trap cleanup EXIT
K=$(grep -l k10temp /sys/class/hwmon/hwmon*/name | head -1); K=${K%name}temp1_input
sectors() { awk '$3=="nvme0n1"{print $6}' /proc/diskstats; }
for arm in "$@"; do
  nc=${arm%:*}; cache=${arm#*:}; tag=ncmoe${nc}_cache$cache
  # start every arm with the model file out of the page cache
  python3 -I -c "import os,sys; f=os.open(sys.argv[1],os.O_RDONLY); os.posix_fadvise(f,0,0,os.POSIX_FADV_DONTNEED)" "$M"
  : > "$out/$tag.server.log"
  s0=$(sectors); t0=$(date +%s)
  systemd-run --user --collect -q --slice=mresearch.slice --unit=$UNIT -p Nice=10 -p MemorySwapMax=0 -p RuntimeMaxSec=600 \
    -p StandardOutput=file:"$out/$tag.server.log" -p StandardError=inherit -E LD_LIBRARY_PATH=$B \
    -E GGML_CUDA_MOE_CACHE_RESERVE_MB=300 -E HGRT_CUDA_SYNC=blocking \
    "$B/llama-server" -m "$M" -ngl 99 --n-cpu-moe "$nc" --moe-cache "$cache" --no-repack --fit off -c 2048 -np 1 \
    -t 2 -tb 2 --poll 0 -fa on --no-warmup --port 8099 --host 127.0.0.1 -lv 4
  ( while systemctl --user is-active -q $UNIT; do
      p=$(systemctl --user show -p MainPID --value $UNIT)
      echo "$(date +%T) rss_kB $(awk '/^VmRSS/{print $2}' /proc/$p/status 2>/dev/null) anon_kB $(awk '/^RssAnon/{print $2}' /proc/$p/status 2>/dev/null) vram_MiB $(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits) cpu_C $(( $(cat $K) / 1000 )) gpu_C $(nvidia-smi --query-gpu=temperature.gpu --format=csv,noheader)"
      sleep 2; done ) > "$out/$tag.samples" 2>/dev/null &
  SP=$!
  until curl -sf http://127.0.0.1:8099/health >/dev/null; do sleep 2; systemctl --user is-active -q $UNIT || { echo "$tag: server died"; tail -5 "$out/$tag.server.log"; break; }; done
  systemctl --user is-active -q $UNIT || continue
  echo "$tag load_s $(( $(date +%s) - t0 )) load_nvme_GB $(( ($(sectors) - s0) * 512 / 1000000000 ))" | tee -a "$out/summary.txt"
  i=0
  for pass in first second; do
    echo "$tag $pass: $(python3 -I "$HERE/req.py" http://127.0.0.1:8099/completion "$T/pg19_0$i.txt" $N nvme0n1)" | tee -a "$out/summary.txt"
    i=$((i+1))
    cg=/sys/fs/cgroup$(systemctl --user show -p ControlGroup --value $UNIT)
    echo "$tag $pass: cgroup_peak_MB $(( $(cat $cg/memory.peak) / 1000000 ))" >> "$out/summary.txt"
  done
  grep -E 'moe-cache|offloaded|CUDA0 .*buffer size|CPU.* buffer size' "$out/$tag.server.log" | tail -14 > "$out/$tag.log.extract" || true
  systemctl --user stop $UNIT; wait $SP || true
  awk -v t="$tag" '{for(i=1;i<NF;i++){v=$(i+1)+0; if($i=="rss_kB"&&v>r)r=v; if($i=="anon_kB"&&v>a)a=v; if($i=="vram_MiB"&&v>m)m=v; if($i=="cpu_C"&&v>c)c=v; if($i=="gpu_C"&&v>g)g=v}} END{printf "%s: peak vram_MiB %d rss_MB %d anon_MB %d cpu_C %d gpu_C %d\n",t,m,r/1000,a/1000,c,g}' "$out/$tag.samples" | tee -a "$out/summary.txt"
  [ -s "$out/watch/verdict.log" ] && { echo "gpu_watch stopped:"; cat "$out/watch/verdict.log"; break; }
done
journalctl -k --since "-25 min" --no-pager | grep -ciE 'Xid|NVRM|fallen' | sed 's/^/kernel GPU error lines: /' | tee -a "$out/summary.txt" || true
