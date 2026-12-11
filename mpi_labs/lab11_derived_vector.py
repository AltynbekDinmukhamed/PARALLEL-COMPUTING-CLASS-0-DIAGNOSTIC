"""Lab 4.1 - Strided column transfer with a derived vector datatype (-n 2).

Run: mpiexec -n 2 python3 lab11_derived_vector.py

Rank 0 passes a flat VIEW of M starting at element c (no data copied) and one
element of Create_vector(rows, 1, cols); MPI walks the stride itself. "No
intermediate copies" refers to user code; the library may still pack
internally.

--- CAPTURED OUTPUT ---
$ mpiexec --oversubscribe -n 2 python3 lab11_derived_vector.py
=== Lab 4.1 derived vector ===
user=dimasaltynbek host=MacBook-Pro-Dimas.local S=4106176303 np=2
PIDs by rank: 0:15910, 1:15911
rank 0: sent column c=303; send buffer shares memory with M: True
rank 1: column 303 received, bit-for-bit equal; first values [0.97251401 0.7042074  0.38331874]
datatype freed on both ranks
(exit code 0)
"""
import numpy as np
from mpi4py import MPI

import common

comm = MPI.COMM_WORLD
rank = comm.Get_rank()
common.require_size(comm, 2)
common.header(comm, "Lab 4.1 derived vector")

rows = cols = 1000
c = common.S % cols
column_type = MPI.DOUBLE.Create_vector(count=rows, blocklength=1, stride=cols)
column_type.Commit()

if rank == 0:
    M = np.random.default_rng(common.S).random((rows, cols))
    start = M.reshape(-1)[c:]
    assert np.shares_memory(start, M), "a copy was made"
    comm.Send([start, 1, column_type], dest=1, tag=11)
    print(f"rank 0: sent column c={c}; send buffer shares memory with M: True", flush=True)
else:
    col = np.empty(rows)
    comm.Recv([col, rows, MPI.DOUBLE], source=0, tag=11)
    expected = np.random.default_rng(common.S).random((rows, cols))[:, c]
    assert col.tobytes() == expected.tobytes(), "bit mismatch"
    print(f"rank 1: column {c} received, bit-for-bit equal; first values {col[:3]}", flush=True)

column_type.Free()
assert column_type == MPI.DATATYPE_NULL
comm.Barrier()
if rank == 0:
    print("datatype freed on both ranks")
