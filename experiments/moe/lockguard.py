"""Stale JIT build locks: every extension build directory's `lock` (HGRT_BUILD_DIR/*, the FoveaKV codec's, the torch
extensions dir).  A lock is deleted only if no compiler or ninja is running and the directory's .so is newer than
every source build.ninja names (a process killed mid-load left build/w8/lock on 2026-12-27; a job hung 78 min).
A stale lock whose .so is out of date is left and reported: exit 3 (the job would build; do that in a CPU unit).
    lockguard.py DIR_GLOB ..."""
import glob
import os
import re
import subprocess
import sys

busy = subprocess.run(["pgrep", "-x", "nvcc|ninja|cicc|cc1plus|ptxas"], capture_output=True).returncode == 0
rc = 0
for g in sys.argv[1:]:
    for lock in glob.glob(os.path.join(g, "lock")):
        d = os.path.dirname(lock)
        if busy:
            print(f"lockguard: {lock}: a build is running, left", flush=True)
            continue
        sos = glob.glob(os.path.join(d, "*.so"))
        nj = os.path.join(d, "build.ninja")
        srcs = re.findall(r"^build \S+\.o: \S+ (\S+)", open(nj).read(), re.M) if os.path.exists(nj) else []
        if sos and srcs and all(os.path.exists(s) for s in srcs) and \
                max(os.path.getmtime(s) for s in sos) > max(os.path.getmtime(s) for s in srcs):
            os.remove(lock)
            print(f"lockguard: {lock}: stale (no build running, .so current), removed", flush=True)
        else:
            print(f"lockguard: {lock}: stale but the .so is missing or older than its sources ({srcs}): left; "
                  f"prebuild in a CPU unit", flush=True)
            rc = 3
sys.exit(rc)
