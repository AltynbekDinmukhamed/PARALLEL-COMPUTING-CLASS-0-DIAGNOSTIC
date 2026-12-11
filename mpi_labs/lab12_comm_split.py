"""Lab 4.2 - Split, Split_type, Exscan and intercommunicator exchange (-n 8).

Run: mpiexec --oversubscribe -n 8 python3 lab12_comm_split.py

Integer vectors keep every sum exact. "inter-group checksum" = own colour
total + other colour total, so it must be identical on all ranks.

--- CAPTURED OUTPUT ---
$ mpiexec --oversubscribe -n 8 python3 lab12_comm_split.py
=== Lab 4.2 communicator split ===
user=dimasaltynbek host=MacBook-Pro-Dimas.local S=4106176303 np=8
PIDs by rank: 0:15915, 1:15916, 2:15917, 3:15918, 4:15919, 5:15920, 6:15921, 7:15922
colour 1 root: own total=1008981, received=990564
colour 0 root: own total=990564, received=1008981
world color  sub  shm  exscan sum   checksum
    0     0    0    0           0    1999545
    1     1    0    1           0    1999545
    2     0    1    2      249186    1999545
    3     1    1    3      250119    1999545
    4     0    2    4      504770    1999545
    5     1    2    5      511420    1999545
    6     0    3    6      744639    1999545
    7     1    3    7      754447    1999545
Exscan and checksum verified against serial recomputation
(exit code 0)
"""
import numpy as np
from mpi4py import MPI

import common

comm = MPI.COMM_WORLD
rank, size = comm.Get_rank(), comm.Get_size()
common.require_size(comm, 8)
common.header(comm, "Lab 4.2 communicator split")


def vector(r):
    return np.random.default_rng(common.S + r).integers(0, 1000, 500, dtype=np.int64)


color = rank % 2
sub = comm.Split(color, key=rank)
shm = comm.Split_type(MPI.COMM_TYPE_SHARED, key=rank)
sub_rank, shm_rank = sub.Get_rank(), shm.Get_rank()

local = vector(rank)
prefix = np.zeros_like(local)
sub.Exscan(local, prefix, op=MPI.SUM)
if sub_rank == 0:
    prefix[:] = 0  # Exscan leaves rank 0 undefined
expected_prefix = sum((vector(r) for r in range(color, rank, 2)), np.zeros(500, dtype=np.int64))
assert np.array_equal(prefix, expected_prefix)

group_total = sub.reduce(int(local.sum()), op=MPI.SUM, root=0)

remote_leader = 1 - color  # world rank of the other group's sub-root
inter = sub.Create_intercomm(0, comm, remote_leader, tag=12)
checksum = None
if sub_rank == 0:
    other = inter.sendrecv(group_total, dest=0, source=0)
    checksum = group_total + other
    print(f"colour {color} root: own total={group_total}, received={other}", flush=True)
checksum = sub.bcast(checksum, root=0)
assert checksum == sum(int(vector(r).sum()) for r in range(size))

table = comm.gather((rank, color, sub_rank, shm_rank, int(prefix.sum()), checksum), root=0)
if rank == 0:
    print(f"{'world':>5} {'color':>5} {'sub':>4} {'shm':>4} {'exscan sum':>11} {'checksum':>10}")
    for row in table:
        print("{:>5} {:>5} {:>4} {:>4} {:>11} {:>10}".format(*row))
    print("Exscan and checksum verified against serial recomputation")

inter.Free()
sub.Free()
shm.Free()
