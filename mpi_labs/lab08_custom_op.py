"""Lab 3.1 - Custom MPI.Op: distributed Top-K unique merge (-n 6).

Run: mpiexec --oversubscribe -n 6 python3 lab08_custom_op.py

The 12 values are sent as ONE element of a contiguous datatype. With count=12
doubles an MPI library may split the reduction into segments, and the operator
would then merge partial arrays.

--- CAPTURED OUTPUT ---
$ mpiexec --oversubscribe -n 6 python3 lab08_custom_op.py
=== Lab 3.1 custom reduction ===
user=dimasaltynbek host=MacBook-Pro-Dimas.local S=4106176303 np=6
PIDs by rank: 0:15875, 1:15876, 2:15877, 3:15878, 4:15879, 5:15880
Top-12 (descending):
   1. 0.999999336999363
   2. 0.999994284711385
   3. 0.999992839139312
   4. 0.999992439913382
   5. 0.999992070528871
   6. 0.999984344061663
   7. 0.999984067253774
   8. 0.999983695251714
   9. 0.999981111345382
  10. 0.999975208895720
  11. 0.999974111980714
  12. 0.999973260343377
matches central sort of 300000 values: True; op and datatype freed
(exit code 0)
"""
import numpy as np
from mpi4py import MPI

import common

K = 12


def merge_topk(inbuf, inoutbuf, datatype):
    a = np.frombuffer(inbuf, dtype=np.float64)
    b = np.frombuffer(inoutbuf, dtype=np.float64)
    b[:] = np.unique(np.concatenate((a, b)))[-K:]  # sorted, unique, largest K


comm = MPI.COMM_WORLD
rank, size = comm.Get_rank(), comm.Get_size()
common.require_size(comm, 6)
common.header(comm, "Lab 3.1 custom reduction")

data = np.random.default_rng(common.S + rank * 7919).random(50_000)
local_top = np.unique(data)[-K:].copy()
result = np.empty(K) if rank == 0 else None

block = MPI.DOUBLE.Create_contiguous(K).Commit()
op = MPI.Op.Create(merge_topk, commute=True)
comm.Reduce([local_top, 1, block], [result, 1, block] if rank == 0 else None, op=op, root=0)
op.Free()
block.Free()

everything = comm.gather(data, root=0)
if rank == 0:
    flat = np.concatenate(everything)
    central = np.unique(flat)[-K:]
    assert flat.size == 300_000
    assert np.array_equal(result, central), "custom reduction mismatch"
    print("Top-12 (descending):")
    for i, v in enumerate(result[::-1], 1):
        print(f"  {i:>2}. {v:.15f}")
    print("matches central sort of 300000 values: True; op and datatype freed")
