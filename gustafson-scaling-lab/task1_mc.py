

import os
import sys
import json
import time
import math
import random
import hashlib
import platform
import resource
import getpass

from multiprocessing import Process
from concurrent.futures import ProcessPoolExecutor


# ============================================================
# TASK 1: MONTE CARLO WEAK SCALING
# Gustafson's Law
# ============================================================

WORKERS = [1, 2, 4, 8]
TRIALS = 3

TARGET_SECONDS = 195
CALIBRATION_PROBE_SECONDS = 3

LOG_FILE = "logs/task1.jsonl"


# ============================================================
# TELEMETRY
# ============================================================

def get_resource_stats():
    usage = resource.getrusage(resource.RUSAGE_SELF)

    return {
        "cpu_user": usage.ru_utime,
        "cpu_system": usage.ru_stime,
        "peak_rss": usage.ru_maxrss,
        "nvcsw": usage.ru_nvcsw,
        "nivcsw": usage.ru_nivcsw,
    }


def machine_identity():
    return (
        f"{os.uname().nodename}:"
        f"{getpass.getuser()}"
    )


def deterministic_seed(worker_id):
    identity = (
        f"{machine_identity()}:{worker_id}"
    )

    digest = hashlib.sha256(
        identity.encode()
    ).hexdigest()

    return int(digest[:16], 16)


def sha256_result(value):
    return hashlib.sha256(
        repr(value).encode()
    ).hexdigest()


def append_jsonl(record):
    os.makedirs("logs", exist_ok=True)

    with open(LOG_FILE, "a") as f:
        f.write(
            json.dumps(record, sort_keys=True)
            + "\n"
        )


# ============================================================
# MONTE CARLO KERNEL
# ============================================================

def monte_carlo_worker(args):
    worker_id, samples = args

    pid = os.getpid()

    seed = deterministic_seed(worker_id)
    rng = random.Random(seed)

    start_ns = time.perf_counter_ns()

    accumulator = 0.0

    for _ in range(samples):
        x = rng.random()

        # Numerical integration:
        # integral_0^1 exp(-x^2) dx

        accumulator += math.exp(-x * x)

    result = accumulator / samples

    elapsed_ns = (
        time.perf_counter_ns() - start_ns
    )

    stats = get_resource_stats()

    return {
        "worker_id": worker_id,
        "pid": pid,
        "seed": seed,
        "samples": samples,
        "result": result,
        "elapsed_ns": elapsed_ns,
        "resource": stats,
    }


# ============================================================
# CALIBRATION
# ============================================================

def calibration_probe():
    print("Starting calibration probe...")

    samples = 100_000

    start = time.perf_counter()

    monte_carlo_worker(
        (0, samples)
    )

    elapsed = time.perf_counter() - start

    print(
        f"Probe: {samples:,} samples "
        f"in {elapsed:.3f} seconds"
    )

    estimated = int(
        samples * TARGET_SECONDS / elapsed
    )

    return max(estimated, 100_000)


def calibrate_n1():
    print("\n=== CALIBRATION ===")

    n1 = calibration_probe()

    print(
        f"Estimated N1: {n1:,}"
    )

    # Single-worker calibration.
    # Adjust workload until measured time
    # approaches the 195-second target.

    while True:
        start = time.perf_counter()

        result = monte_carlo_worker(
            (0, n1)
        )

        elapsed = time.perf_counter() - start

        print(
            f"N1={n1:,} | "
            f"time={elapsed:.2f}s"
        )

        if 180 <= elapsed <= 210:
            print("Calibration successful.")
            break

        if elapsed < 180:
            factor = TARGET_SECONDS / max(
                elapsed, 0.01
            )

            n1 = int(n1 * factor * 0.95)

        else:
            factor = TARGET_SECONDS / elapsed

            n1 = int(n1 * factor * 0.95)

        n1 = max(n1, 100_000)

    return n1, result


# ============================================================
# EXPERIMENT
# ============================================================

def run_trial(n1, p, trial, baseline_time):
    total_samples = p * n1

    print(
        f"\nTask 1 | p={p} | trial={trial} | "
        f"samples={total_samples:,}"
    )

    setup_start = time.perf_counter_ns()

    jobs = [
        (worker_id, n1)
        for worker_id in range(p)
    ]

    setup_ns = (
        time.perf_counter_ns() - setup_start
    )

    parent_pid = os.getpid()

    parent_stats_before = get_resource_stats()

    parallel_start_ns = time.perf_counter_ns()

    with ProcessPoolExecutor(
        max_workers=p
    ) as executor:

        results = list(
            executor.map(
                monte_carlo_worker,
                jobs
            )
        )

    parallel_end_ns = time.perf_counter_ns()

    reduce_start_ns = time.perf_counter_ns()

    total_sum = sum(
        r["result"] * r["samples"]
        for r in results
    )

    final_result = total_sum / total_samples

    final_hash = sha256_result(
        final_result
    )

    reduce_end_ns = time.perf_counter_ns()

    parent_stats_after = get_resource_stats()

    Tsetup = setup_ns / 1e9

    Tparallel = (
        parallel_end_ns - parallel_start_ns
    ) / 1e9

    Treduce = (
        reduce_end_ns - reduce_start_ns
    ) / 1e9

    total_time = Tsetup + Tparallel + Treduce

    alpha = (
        (Tsetup + Treduce) / total_time
        if total_time > 0
        else 0.0
    )

    Eweak = (
        baseline_time / total_time
        if total_time > 0
        else 0.0
    )

    Sscaled = (
        p - alpha * (p - 1)
    )

    record = {
        "task": 1,
        "experiment": "monte_carlo_weak_scaling",
        "timestamp": time.time(),

        "parent_pid": parent_pid,
        "worker_pids": [
            r["pid"] for r in results
        ],

        "p": p,
        "N1": n1,
        "total_samples": total_samples,
        "trial": trial,

        "Tsetup": Tsetup,
        "Tparallel": Tparallel,
        "Treduce": Treduce,
        "Tp": total_time,

        "alpha": alpha,
        "Eweak": Eweak,
        "Sscaled": Sscaled,

        "result": final_result,
        "sha256": final_hash,

        "workers": results,

        "parent_resource_before":
            parent_stats_before,

        "parent_resource_after":
            parent_stats_after,

        "machine": platform.platform(),
        "python": sys.version,
    }

    append_jsonl(record)

    print(
        f"Tp={total_time:.3f}s | "
        f"alpha={alpha:.4f} | "
        f"Eweak={Eweak:.4f} | "
        f"Sscaled={Sscaled:.4f}"
    )

    print(
        f"SHA256: {final_hash}"
    )

    return total_time


# ============================================================
# MAIN
# ============================================================

def main():
    print("=" * 60)
    print("GUSTAFSON WEAK SCALING - TASK 1")
    print("=" * 60)

    print(
        f"Machine: {platform.machine()}"
    )

    print(
        f"CPU count: {os.cpu_count()}"
    )

    print(
        f"PID: {os.getpid()}"
    )

    print(
        f"Target calibration: {TARGET_SECONDS}s"
    )

    n1, calibration_result = calibrate_n1()

    baseline_time = calibration_result[
        "elapsed_ns"
    ] / 1e9

    print(
        f"\nCalibrated N1: {n1:,}"
    )

    print(
        f"Baseline T1: {baseline_time:.2f}s"
    )

    # Save calibration metadata.

    append_jsonl({
        "task": 1,
        "type": "calibration",
        "timestamp": time.time(),
        "N1": n1,
        "T1": baseline_time,
        "pid": os.getpid(),
        "sha256": sha256_result(
            calibration_result["result"]
        ),
    })

    # Weak scaling experiments.

    for p in WORKERS:
        for trial in range(1, TRIALS + 1):

            run_trial(
                n1=n1,
                p=p,
                trial=trial,
                baseline_time=baseline_time,
            )

    print("\nTASK 1 COMPLETED")
    print(f"Results saved to {LOG_FILE}")


if __name__ == "__main__":
    main()
