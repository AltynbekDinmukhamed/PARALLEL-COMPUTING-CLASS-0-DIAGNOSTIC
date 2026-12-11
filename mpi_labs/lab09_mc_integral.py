"""Lab 3.2 - Parallel Monte Carlo with independent sub-streams (-n 8).

Run: mpiexec --oversubscribe -n 8 python3 lab09_mc_integral.py

I = integral over [0,1]^5 of exp(-sum x_i^2) * cos(x1*x2 + x3 - x4*x5).
One Allreduce carries (n, sum f, sum f^2), enough for the global mean and the
pooled sample variance. 99% CI: mean +/- 2.5758 * sqrt(var / n).

--- CAPTURED OUTPUT ---
$ mpiexec --oversubscribe -n 8 python3 lab09_mc_integral.py
=== Lab 3.2 Monte Carlo ===
user=dimasaltynbek host=MacBook-Pro-Dimas.local S=4106176303 np=8
PIDs by rank: 0:15082, 1:15083, 2:15084, 3:15085, 4:15086, 5:15087, 6:15088, 7:15089
rank 0: SeedSequence spawn_key=(0,)
rank 1: SeedSequence spawn_key=(1,)
rank 2: SeedSequence spawn_key=(2,)
rank 3: SeedSequence spawn_key=(3,)
rank 4: SeedSequence spawn_key=(4,)
rank 5: SeedSequence spawn_key=(5,)
rank 6: SeedSequence spawn_key=(6,)
rank 7: SeedSequence spawn_key=(7,)
samples=20000000
I estimate      = 0.19766483
pooled variance = 0.02281428
99% CI          = [0.19757783, 0.19775183]  (half-width 8.70e-05)
(exit code 0)
"""
import numpy as np
from mpi4py import MPI

import common

comm = MPI.COMM_WORLD
rank, size = comm.Get_rank(), comm.Get_size()
common.require_size(comm, 8)
common.header(comm, "Lab 3.2 Monte Carlo")

SAMPLES, CHUNK, Z99 = 2_500_000, 250_000, 2.5758293035489004
child = np.random.SeedSequence(common.S).spawn(size)[rank]
rng = np.random.default_rng(child)

local = np.zeros(3)
for start in range(0, SAMPLES, CHUNK):
    x = rng.random((min(CHUNK, SAMPLES - start), 5))
    f = np.exp(-np.sum(x * x, axis=1)) * np.cos(x[:, 0] * x[:, 1] + x[:, 2] - x[:, 3] * x[:, 4])
    local += (f.size, f.sum(), np.dot(f, f))

total = np.empty(3)
comm.Allreduce(local, total, op=MPI.SUM)

keys = comm.gather(child.spawn_key, root=0)
if rank == 0:
    n, s, ss = total
    mean = s / n
    var = (ss - n * mean**2) / (n - 1)
    half = Z99 * np.sqrt(var / n)
    for r, key in enumerate(keys):
        print(f"rank {r}: SeedSequence spawn_key={key}")
    print(f"samples={int(n)}")
    print(f"I estimate      = {mean:.8f}")
    print(f"pooled variance = {var:.8f}")
    print(f"99% CI          = [{mean - half:.8f}, {mean + half:.8f}]  (half-width {half:.2e})")
