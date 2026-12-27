"""Loud jobs (gpu_job.sh puts this directory first on PYTHONPATH, so it replaces the system sitecustomize, whose only
job is Ubuntu's apport excepthook).
- any uncaught exception, in the main thread or any thread, prints its traceback and ends the process at once with
  os._exit(1): no interpreter shutdown, so no join on loader / worker threads that can wait forever;
- SIGUSR1 dumps every thread's stack to stderr (systemctl --user kill -s USR1 <unit>);
- every LOUD_STALL seconds (default 0 = off) every thread's stack is dumped.  Off by default: 2026-12-27 the 600 s dump
  segfaulted a 32K spec run (faulthandler walking 40+ live threads); use SIGUSR1 on demand instead."""
import faulthandler
import os
import signal
import sys
import threading
import traceback


def _die(kind, tb_args):
    try:
        sys.stderr.write(f"\nLOUD: uncaught exception in {kind}; exiting with status 1\n")
        traceback.print_exception(*tb_args, file=sys.stderr)
        sys.stderr.flush()
        sys.stdout.flush()
    finally:
        os._exit(1)


def _hook(t, v, tb):
    if issubclass(t, KeyboardInterrupt):
        sys.__excepthook__(t, v, tb)
        os._exit(130)
    _die("main thread", (t, v, tb))


def _thook(a):
    if a.exc_type is SystemExit:
        return
    _die(f"thread {a.thread.name if a.thread else '?'}", (a.exc_type, a.exc_value, a.exc_traceback))


sys.excepthook = _hook
threading.excepthook = _thook
faulthandler.enable(all_threads=True)
faulthandler.register(signal.SIGUSR1, all_threads=True, chain=False)
_s = int(os.environ.get("LOUD_STALL", "0"))
if _s > 0:
    faulthandler.dump_traceback_later(_s, repeat=True)
