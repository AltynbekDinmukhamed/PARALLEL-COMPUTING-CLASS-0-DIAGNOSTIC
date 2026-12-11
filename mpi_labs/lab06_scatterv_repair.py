"""Lab 2.2 - Scatterv/Gatherv displacement repair (-n 3, 5, 7).

Run: mpiexec --oversubscribe -n 5 python3 lab06_scatterv_repair.py

The three bugs:
1. Element loss: counts = [L // P] * P drops the L % P remainder, and displs
   built from L // P never reaches the tail of the array.
2. Buffer sizing: every receive buffer has L // P elements, although the first
   L % P ranks must hold one more; buffers must be counts[rank] long.
3. Type/layout assumption: MPI.DOUBLE is declared without ensuring the arrays
   are contiguous float64; other dtypes or strided views would be misread.

--- CAPTURED OUTPUT ---
$ mpiexec --oversubscribe -n 3 python3 lab06_scatterv_repair.py
=== Lab 2.2 Scatterv repair ===
user=dimasaltynbek host=MacBook-Pro-Dimas.local S=4106176303 np=3
PIDs by rank: 0:15836, 1:15837, 2:15838
L=1041 P=3 remainder=0
FAULTY: 0 elements never written
counts=[347, 347, 347]
displs=[0, 347, 694]
FIXED: all 1041 elements exactly equal to the serial NumPy reference
(exit code 0)
$ mpiexec --oversubscribe -n 5 python3 lab06_scatterv_repair.py
=== Lab 2.2 Scatterv repair ===
user=dimasaltynbek host=MacBook-Pro-Dimas.local S=4106176303 np=5
PIDs by rank: 0:15841, 1:15842, 2:15843, 3:15844, 4:15845
L=1041 P=5 remainder=1
FAULTY: 1 elements never written
counts=[209, 208, 208, 208, 208]
displs=[0, 209, 417, 625, 833]
FIXED: all 1041 elements exactly equal to the serial NumPy reference
(exit code 0)
$ mpiexec --oversubscribe -n 7 python3 lab06_scatterv_repair.py
=== Lab 2.2 Scatterv repair ===
user=dimasaltynbek host=MacBook-Pro-Dimas.local S=4106176303 np=7
PIDs by rank: 0:15848, 1:15849, 2:15850, 3:15851, 4:15852, 5:15853, 6:15854
L=1041 P=7 remainder=5
FAULTY: 5 elements never written
counts=[149, 149, 149, 149, 149, 148, 148]
displs=[0, 149, 298, 447, 596, 745, 893]
FIXED: all 1041 elements exactly equal to the serial NumPy reference
(exit code 0)
"""
import numpy as np
from mpi4py import MPI

import common

comm = MPI.COMM_WORLD
rank, size = comm.Get_rank(), comm.Get_size()
common.header(comm, "Lab 2.2 Scatterv repair")
L = 1000 + (common.S % 313)

global_arr = out_arr = None
if rank == 0:
    global_arr = np.ascontiguousarray(
        np.random.default_rng(common.S).uniform(-10, 10, L), dtype=np.float64)

# --- faulty version (consistent sizes, so it runs but silently loses data) ---
counts = [L // size] * size
displs = [i * (L // size) for i in range(size)]
local = np.empty(L // size, dtype=np.float64)
if rank == 0:
    out_arr = np.full(L, np.nan)
comm.Scatterv([global_arr, counts, displs, MPI.DOUBLE], local, root=0)
local = np.sin(local) + rank
comm.Gatherv(local, [out_arr, counts, displs, MPI.DOUBLE], root=0)
if rank == 0:
    print(f"L={L} P={size} remainder={L % size}")
    print(f"FAULTY: {int(np.isnan(out_arr).sum())} elements never written")

# --- repaired version ---
base, rem = divmod(L, size)
counts = [base + (r < rem) for r in range(size)]
displs = [sum(counts[:r]) for r in range(size)]
local = np.empty(counts[rank], dtype=np.float64)
if rank == 0:
    out_arr = np.full(L, np.nan)
comm.Scatterv([global_arr, counts, displs, MPI.DOUBLE], local, root=0)
local = np.sin(local) + rank
comm.Gatherv(local, [out_arr, counts, displs, MPI.DOUBLE], root=0)

if rank == 0:
    reference = np.sin(global_arr) + np.repeat(np.arange(size), counts)
    assert sum(counts) == L
    assert np.array_equal(out_arr, reference), "mismatch with serial reference"
    print(f"counts={counts}\ndispls={displs}")
    print(f"FIXED: all {L} elements exactly equal to the serial NumPy reference")
