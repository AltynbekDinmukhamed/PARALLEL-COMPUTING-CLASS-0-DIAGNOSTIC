"""Task 4: strong (Amdahl) vs. weak (Gustafson) scaling of a Mandelbrot render."""
import hashlib
from concurrent.futures import ProcessPoolExecutor

from common import SCALE, SEED, start_log, trial, worker_info

WIDTH = max(100, int(800 * SCALE))
BASE_ROWS = max(32, int(400 * SCALE))
SHIFT = int(SEED[:4], 16) / 65535 * 0.01


def row(args):
    y, height = args
    ci = -1.2 + 2.4 * y / height + SHIFT
    out = bytearray(WIDTH)
    for x in range(WIDTH):
        c = complex(-2.0 + 3.0 * x / WIDTH, ci)
        z, n = 0j, 0
        while n < 200 and abs(z) <= 2:
            z, n = z * z + c, n + 1
        out[x] = n
    return bytes(out), worker_info()


def run(p, height):
    jobs = [(y, height) for y in range(height)]
    if p == 1:
        res = [row(j) for j in jobs]
    else:
        with ProcessPoolExecutor(p) as ex:
            res = list(ex.map(row, jobs, chunksize=1))
    workers = {w["pid"]: w for _, w in res}
    header = f"P5 {WIDTH} {height} 255\n".encode()   # serial part
    return header + b"".join(r for r, _ in res), list(workers.values())


if __name__ == "__main__":
    log = start_log("task4")
    for p in (1, 2, 4, 8, 16):
        for mode, height in (("strong", BASE_ROWS), ("weak", BASE_ROWS * p)):
            for rep in range(3):
                trial(log, lambda: run(p, height), task=4, mode=mode, p=p, rep=rep, rows=height)
