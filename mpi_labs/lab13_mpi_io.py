"""Lab 4.3 - Collective binary I/O with file views (-n 4).

Run: mpiexec --oversubscribe -n 4 python3 lab13_mpi_io.py

--- CAPTURED OUTPUT ---
$ mpiexec --oversubscribe -n 4 python3 lab13_mpi_io.py
=== Lab 4.3 MPI-IO ===
user=dimasaltynbek host=MacBook-Pro-Dimas.local S=4106176303 np=4
PIDs by rank: 0:15925, 1:15926, 2:15927, 3:15928
output_4106176303.bin: 800000 bytes, 100000 int64, contiguous and strictly increasing
first=4106176303 last=4106501302
file deleted: True
(exit code 0)
"""
import os

import numpy as np
from mpi4py import MPI

import common

comm = MPI.COMM_WORLD
rank, size = comm.Get_rank(), comm.Get_size()
common.require_size(comm, 4)
common.header(comm, "Lab 4.3 MPI-IO")

N = 25_000
path = f"output_{common.S}.bin"
local = common.S + rank * 100_000 + np.arange(N, dtype=np.int64)

fh = MPI.File.Open(comm, path, MPI.MODE_CREATE | MPI.MODE_WRONLY)
fh.Set_size(0)
fh.Set_view(disp=rank * N * 8, etype=MPI.INT64_T, filetype=MPI.INT64_T)
fh.Write_all(local)
fh.Close()
comm.Barrier()

if rank == 0:
    data = np.fromfile(path, dtype=np.int64)
    expected = np.concatenate([common.S + r * 100_000 + np.arange(N, dtype=np.int64) for r in range(size)])
    assert os.path.getsize(path) == size * N * 8
    assert np.array_equal(data, expected), "layout mismatch"
    assert np.all(np.diff(data) > 0), "not strictly ordered"
    print(f"{path}: {os.path.getsize(path)} bytes, {data.size} int64, contiguous and strictly increasing")
    print(f"first={data[0]} last={data[-1]}")
    os.remove(path)
    print(f"file deleted: {not os.path.exists(path)}")
