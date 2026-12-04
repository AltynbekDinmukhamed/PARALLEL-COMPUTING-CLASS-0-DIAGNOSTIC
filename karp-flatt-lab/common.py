"""Shared helpers: telemetry, Karp-Flatt metrics, logging (stdlib only)."""
import getpass
import hashlib
import json
import os
import resource
import time

# SCALE < 1 is a quick smoke test; its logs go to a separate folder.
SCALE = float(os.environ.get("SCALE", "1"))
ROOT = os.path.dirname(os.path.abspath(__file__))
LOGDIR = os.path.join(ROOT, "logs" if SCALE == 1 else "logs_smoke")
SEED = hashlib.sha256(f"{os.uname().nodename}:{getpass.getuser()}".encode()).hexdigest()


def worker_info():
    r = resource.getrusage(resource.RUSAGE_SELF)
    return {"pid": os.getpid(), "nvcsw": r.ru_nvcsw, "nivcsw": r.ru_nivcsw,
            "cpu_ns": time.process_time_ns()}


def start_log(name):
    os.makedirs(LOGDIR, exist_ok=True)
    path = os.path.join(LOGDIR, name + ".jsonl")
    open(path, "w").close()
    return path


def trial(log, fn, **meta):
    """Run fn() -> (output_bytes, [worker_info]) once and log the measurement."""
    r0 = resource.getrusage(resource.RUSAGE_SELF)
    c0, t0 = time.process_time_ns(), time.perf_counter_ns()
    output, workers = fn()
    t1, c1 = time.perf_counter_ns(), time.process_time_ns()
    r1 = resource.getrusage(resource.RUSAGE_SELF)
    rec = dict(meta, seed=SEED, pid=os.getpid(),
               worker_pids=sorted({w["pid"] for w in workers}), workers=workers,
               perf_start_ns=t0, perf_end_ns=t1, wall_s=(t1 - t0) / 1e9,
               process_time_ns=c1 - c0,
               nvcsw=r1.ru_nvcsw - r0.ru_nvcsw, nivcsw=r1.ru_nivcsw - r0.ru_nivcsw,
               sha256=hashlib.sha256(output).hexdigest(), unix_time=time.time())
    line = json.dumps(rec)
    with open(log, "a") as f:
        f.write(line + "\n")
    shown = {k: rec[k] for k in meta}
    print(shown, f"wall={rec['wall_s']:.2f}s sha={rec['sha256'][:12]}", flush=True)
    return rec


def metrics(t1, tp, p):
    s = t1 / tp
    e = None if p == 1 else (1 / s - 1 / p) / (1 - 1 / p)
    return s, s / p, e
