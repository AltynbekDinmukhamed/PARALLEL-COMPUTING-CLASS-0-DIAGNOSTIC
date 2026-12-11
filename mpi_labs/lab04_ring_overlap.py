"""Lab 1.4 - Non-blocking ring shift with latency hiding (-n 8).

Run: mpiexec --oversubscribe -n 8 python3 lab04_ring_overlap.py

Overlapped: Isend/Irecv -> compute -> Waitall.
Serialized: Isend/Irecv -> Waitall -> compute.
The gain depends on the MPI progress engine: without an asynchronous progress
thread a large rendezvous transfer mostly advances only inside MPI calls, and
with more ranks than cores computation and copying compete for the CPU. A
ratio close to 1 (or below) is therefore a legitimate measurement.

--- CAPTURED OUTPUT ---
$ mpiexec --oversubscribe -n 8 python3 lab04_ring_overlap.py
=== Lab 1.4 ring overlap ===
user=dimasaltynbek host=MacBook-Pro-Dimas.local S=4106176303 np=8
PIDs by rank: 0:15017, 1:15018, 2:15019, 3:15020, 4:15021, 5:15022, 6:15023, 7:15024
8 hops of 2000000 float64; every rank recovered its vector (np.allclose)
overlapped : 0.1965 s
serialized : 0.1985 s
serialized/overlapped ratio: 1.010
(exit code 0)
"""
import os

for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[var] = "1"

import numpy as np
from mpi4py import MPI

import common

comm = MPI.COMM_WORLD
rank, size = comm.Get_rank(), comm.Get_size()
common.require_size(comm, 8)
common.header(comm, "Lab 1.4 ring overlap")

N = 2_000_000
original = np.full(N, (common.S % 97) + rank * 0.5)
right, left = (rank + 1) % size, (rank - 1) % size
rng = np.random.default_rng(common.S + rank)
A, x = rng.random((2000, 2000)), rng.random(2000)


def compute():
    y = x
    for _ in range(4):
        y = A @ y
        y = y / np.linalg.norm(y)
    return float(np.dot(y, x))


def ring(overlap):
    send, recv = original.copy(), np.empty(N)
    comm.Barrier()
    t0 = MPI.Wtime()
    for _ in range(size):
        reqs = [comm.Irecv(recv, source=left, tag=4), comm.Isend(send, dest=right, tag=4)]
        if overlap:
            compute()
            MPI.Request.Waitall(reqs)
        else:
            MPI.Request.Waitall(reqs)
            compute()
        send, recv = recv, send
    elapsed = comm.allreduce(MPI.Wtime() - t0, op=MPI.MAX)
    assert np.allclose(send, original), f"rank {rank}: vector not recovered"
    return elapsed


ring(True)  # warmup
t_over = np.mean([ring(True) for _ in range(3)])
t_ser = np.mean([ring(False) for _ in range(3)])
if rank == 0:
    print(f"{size} hops of {N} float64; every rank recovered its vector (np.allclose)")
    print(f"overlapped : {t_over:.4f} s")
    print(f"serialized : {t_ser:.4f} s")
    print(f"serialized/overlapped ratio: {t_ser / t_over:.3f}")
