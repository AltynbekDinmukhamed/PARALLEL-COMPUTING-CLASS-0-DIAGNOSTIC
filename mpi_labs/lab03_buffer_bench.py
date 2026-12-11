"""Lab 1.3 - Pickle bcast vs. buffer-protocol Bcast (-n 4).

Run: mpiexec --oversubscribe -n 4 python3 lab03_buffer_bench.py

Analysis:
* comm.bcast pickles the matrix on the root (an extra ~128 MiB copy), sends
  the byte stream and unpickles a new object on every other rank.
* comm.Bcast hands the array's own memory to MPI: no serialization and no
  allocation, the receivers reuse a preallocated buffer.
* M[:, ::2] is a strided view: its elements are 16 bytes apart, so it is
  neither C- nor Fortran-contiguous. The buffer protocol cannot describe it as
  one flat block, and mpi4py raises (BufferError/ValueError) instead of
  silently sending the wrong bytes. All ranks attempt it here, so all fail
  before communicating; if only the root did, the others would hang.
  Fix: np.ascontiguousarray (one copy) or an MPI derived datatype (lab11).

--- CAPTURED OUTPUT ---
$ mpiexec --oversubscribe -n 4 python3 lab03_buffer_bench.py
=== Lab 1.3 buffer benchmark ===
user=dimasaltynbek host=MacBook-Pro-Dimas.local S=4106176303 np=4
PIDs by rank: 0:15811, 1:15812, 2:15813, 3:15814
matrix (4096, 4096), 128 MiB, 15 iterations after 2 warmups
method            mean s     min s     max s
(a) bcast         0.0778    0.0744    0.0845
(b) Bcast         0.0188    0.0173    0.0205
mean bcast/Bcast ratio: 4.14x
view shape=(4096, 2048) strides=(32768, 16) C-contiguous=False
Bcast(view) -> BufferError: dlpack: buffer is not contiguous
Bcast(np.ascontiguousarray(view)) -> OK, verified
(exit code 0)
"""
import numpy as np
from mpi4py import MPI

import common

comm = MPI.COMM_WORLD
rank = comm.Get_rank()
common.require_size(comm, 4)
common.header(comm, "Lab 1.3 buffer benchmark")

SHAPE, WARMUP, ITERS = (4096, 4096), 2, 15
M = np.random.default_rng(common.S).random(SHAPE) if rank == 0 else np.empty(SHAPE)


def bench(op):
    times = []
    for i in range(WARMUP + ITERS):
        comm.Barrier()
        t0 = MPI.Wtime()
        op()
        dt = comm.allreduce(MPI.Wtime() - t0, op=MPI.MAX)
        if i >= WARMUP:
            times.append(dt)
    return np.array(times)


def pickled():
    comm.bcast(M if rank == 0 else None, root=0)


def buffered():
    comm.Bcast(M, root=0)


t_low, t_up = bench(pickled), bench(buffered)
expected = np.random.default_rng(common.S).random(SHAPE)
assert np.array_equal(M, expected), "Bcast corrupted data"

if rank == 0:
    print(f"matrix {SHAPE}, {M.nbytes / 2**20:.0f} MiB, {ITERS} iterations after {WARMUP} warmups")
    print(f"{'method':<14}{'mean s':>10}{'min s':>10}{'max s':>10}")
    for name, t in (("(a) bcast", t_low), ("(b) Bcast", t_up)):
        print(f"{name:<14}{t.mean():>10.4f}{t.min():>10.4f}{t.max():>10.4f}")
    print(f"mean bcast/Bcast ratio: {t_low.mean() / t_up.mean():.2f}x")

view = M[:, ::2]
try:
    comm.Bcast(view, root=0)
    outcome = "no exception"
except (BufferError, ValueError) as exc:
    outcome = f"{type(exc).__name__}: {exc}"

fixed = np.ascontiguousarray(view)
comm.Bcast(fixed, root=0)
assert np.array_equal(fixed, expected[:, ::2])
if rank == 0:
    print(f"view shape={view.shape} strides={view.strides} C-contiguous={view.flags.c_contiguous}")
    print(f"Bcast(view) -> {outcome}")
    print("Bcast(np.ascontiguousarray(view)) -> OK, verified")
