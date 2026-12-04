"""Task 1: proof-of-work nonce search with a process pool."""
import hashlib
import struct
from concurrent.futures import ProcessPoolExecutor

from common import SCALE, SEED, start_log, trial, worker_info

NBLOCKS = max(2, int(100 * SCALE))
NONCES = max(1000, int(500_000 * SCALE))


def mine(block):
    header = hashlib.sha256(f"{SEED}:block:{block}".encode()).digest()
    best = None
    for nonce in range(NONCES):
        d = hashlib.sha256(header + struct.pack("<I", nonce)).digest()
        if best is None or d < best[0]:
            best = (d, nonce)
    return struct.pack("<II", block, best[1]) + best[0], worker_info()


def run(p):
    if p == 1:
        res = [mine(b) for b in range(NBLOCKS)]
    else:
        with ProcessPoolExecutor(p) as ex:
            res = list(ex.map(mine, range(NBLOCKS)))
    # keep the latest (cumulative) counters of each worker
    workers = {w["pid"]: w for _, w in res}
    return b"".join(r for r, _ in res), list(workers.values())


if __name__ == "__main__":
    log = start_log("task1")
    hashes = {trial(log, lambda: run(p), task=1, p=p, rep=rep)["sha256"]
              for p in (1, 2, 4, 8, 16) for rep in range(3)}
    assert len(hashes) == 1, "outputs differ between runs"
