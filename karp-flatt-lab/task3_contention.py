"""Task 3: one global lock + I/O inside the critical section vs. sharded locks."""
import hashlib
import multiprocessing as mp
import struct
import time

from common import SCALE, SEED, start_log, trial, worker_info

OPS = max(160, int(4000 * SCALE))   # total operations (strong scaling)
SHARDS = 64


def worker(wid, p, mode, locks, table, q):
    local = {}
    for op in range(wid, OPS, p):
        d = hashlib.pbkdf2_hmac("sha256", f"{SEED}:{op}".encode(), b"k", 200)
        slot = int.from_bytes(d[:4], "little") % SHARDS
        val = int.from_bytes(d[4:8], "little")
        if mode == "global":
            with locks[0]:
                time.sleep(0.001)          # simulated I/O while holding the lock
                table[slot] += val
        else:
            time.sleep(0.001)              # I/O outside any lock
            local[slot] = local.get(slot, 0) + val
    for slot, val in local.items():
        with locks[slot]:
            table[slot] += val
    q.put(worker_info())


def run(p, mode):
    locks = [mp.Lock() for _ in range(SHARDS)]
    table = mp.Array("Q", SHARDS, lock=False)
    q = mp.Queue()
    procs = [mp.Process(target=worker, args=(i, p, mode, locks, table, q)) for i in range(p)]
    for pr in procs:
        pr.start()
    workers = [q.get() for _ in procs]
    for pr in procs:
        pr.join()
        assert pr.exitcode == 0
    return struct.pack(f"<{SHARDS}Q", *table), workers


if __name__ == "__main__":
    log = start_log("task3")
    hashes = set()
    for mode in ("global", "sharded"):
        for p in (1, 2, 4, 8, 16, 32):
            for rep in range(3):
                rec = trial(log, lambda: run(p, mode), task=3, mode=mode, p=p, rep=rep)
                hashes.add(rec["sha256"])
    assert len(hashes) == 1, "outputs differ between runs"
