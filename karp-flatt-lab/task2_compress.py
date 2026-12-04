"""Task 2: parallel chunk compression with a serial ordered write."""
import hashlib
import io
import random
import zlib
from concurrent.futures import ProcessPoolExecutor

from common import SCALE, SEED, start_log, trial, worker_info

TOTAL_MB = max(4, int(256 * SCALE))
CHUNK = 1 << 20


def chunk(i):
    rng = random.Random(f"{SEED}:{i}")
    words = [rng.randbytes(8) for _ in range(512)]
    return b"".join(rng.choices(words, k=CHUNK // 8))


def compress(i):
    return zlib.compress(chunk(i), 6), worker_info()


def run(p):
    out, workers = io.BytesIO(), {}
    ex = ProcessPoolExecutor(p) if p > 1 else None
    results = ex.map(compress, range(TOTAL_MB)) if ex else map(compress, range(TOTAL_MB))
    for data, w in results:  # map preserves order
        out.write(len(data).to_bytes(4, "little") + data)
        workers[w["pid"]] = w
    if ex:
        ex.shutdown()
    return out.getvalue(), list(workers.values())


if __name__ == "__main__":
    log = start_log("task2")
    hashes = {trial(log, lambda: run(p), task=2, p=p, rep=rep)["sha256"]
              for p in (1, 2, 4, 8, 16) for rep in range(3)}
    assert len(hashes) == 1, "outputs differ between runs"
