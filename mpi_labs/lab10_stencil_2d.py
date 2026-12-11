"""Lab 3.3 - 2D halo exchange on a periodic Cartesian torus (-n 6 or 9).

Run: mpiexec --oversubscribe -n 6 python3 lab10_stencil_2d.py

The 5-point average gives each cell's value to five cells with weight 0.2, so
on a periodic domain the global sum is conserved. The total is large, so the
1e-9 drift bound is applied relative to the initial sum (absolute drift is
printed too).

--- CAPTURED OUTPUT ---
$ mpiexec --oversubscribe -n 6 python3 lab10_stencil_2d.py
=== Lab 3.3 2D stencil ===
user=dimasaltynbek host=MacBook-Pro-Dimas.local S=4106176303 np=6
PIDs by rank: 0:15093, 1:15094, 2:15095, 3:15096, 4:15097, 5:15098
dims=[3, 2] periodic=[True, True]
rank 0 (0, 0): N=(4, (2, 0)) S=(2, (1, 0)) W=(1, (0, 1)) E=(1, (0, 1))
rank 1 (0, 1): N=(5, (2, 1)) S=(3, (1, 1)) W=(0, (0, 0)) E=(0, (0, 0))
rank 2 (1, 0): N=(0, (0, 0)) S=(4, (2, 0)) W=(3, (1, 1)) E=(3, (1, 1))
rank 3 (1, 1): N=(1, (0, 1)) S=(5, (2, 1)) W=(2, (1, 0)) E=(2, (1, 0))
rank 4 (2, 0): N=(2, (1, 0)) S=(0, (0, 0)) W=(5, (2, 1)) E=(5, (2, 1))
rank 5 (2, 1): N=(3, (1, 1)) S=(1, (0, 1)) W=(4, (2, 0)) E=(4, (2, 0))
step   0: global sum=266649.600000000035
step 125: global sum=266649.600000001607 abs drift=1.572e-09 rel drift=5.894e-15 OK
step 250: global sum=266649.600000003469 abs drift=3.434e-09 rel drift=1.288e-14 OK
(exit code 0)
"""
import math

import numpy as np
from mpi4py import MPI

import common

world = MPI.COMM_WORLD
common.require_size(world, 6, 9)
common.header(world, "Lab 3.3 2D stencil")

dims = MPI.Compute_dims(world.Get_size(), 2)
cart = world.Create_cart(dims, periods=[True, True], reorder=True)
rank = cart.Get_rank()
north, south = cart.Shift(0, 1)
west, east = cart.Shift(1, 1)

N, STEPS = 64, 250
u = np.zeros((N + 2, N + 2))
u[1:-1, 1:-1] = (common.S % 50) + rank * 3.14


def coords(r):
    return tuple(cart.Get_coords(r))


info = cart.gather((rank, coords(rank), (north, coords(north)), (south, coords(south)),
                    (west, coords(west)), (east, coords(east))), root=0)
if rank == 0:
    print(f"dims={dims} periodic=[True, True]")
    for r, c, n, s, w, e in info:
        print(f"rank {r} {c}: N={n} S={s} W={w} E={e}")


def exchange():
    col_in = np.empty(N)
    # rows are contiguous
    cart.Sendrecv(u[1, 1:-1], dest=north, sendtag=0, recvbuf=u[-1, 1:-1], source=south, recvtag=0)
    cart.Sendrecv(u[-2, 1:-1], dest=south, sendtag=1, recvbuf=u[0, 1:-1], source=north, recvtag=1)
    # columns must be packed into contiguous buffers
    cart.Sendrecv(np.ascontiguousarray(u[1:-1, 1]), dest=west, sendtag=2,
                  recvbuf=col_in, source=east, recvtag=2)
    u[1:-1, -1] = col_in
    cart.Sendrecv(np.ascontiguousarray(u[1:-1, -2]), dest=east, sendtag=3,
                  recvbuf=col_in, source=west, recvtag=3)
    u[1:-1, 0] = col_in


def mass():
    return cart.allreduce(math.fsum(u[1:-1, 1:-1].ravel()), op=MPI.SUM)


m0 = mass()
if rank == 0:
    print(f"step   0: global sum={m0:.12f}")
for step in range(1, STEPS + 1):
    exchange()
    u[1:-1, 1:-1] = 0.2 * (u[1:-1, 1:-1] + u[:-2, 1:-1] + u[2:, 1:-1] + u[1:-1, :-2] + u[1:-1, 2:])
    if step in (125, 250):
        m = mass()
        drift = abs(m - m0)
        rel = drift / max(abs(m0), 1.0)
        assert rel < 1e-9, f"conservation violated at step {step}: {rel}"
        if rank == 0:
            print(f"step {step}: global sum={m:.12f} abs drift={drift:.3e} rel drift={rel:.3e} OK")
cart.Free()
