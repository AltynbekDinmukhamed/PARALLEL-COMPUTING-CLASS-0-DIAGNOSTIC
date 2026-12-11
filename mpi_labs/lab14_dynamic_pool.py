"""Lab 4.4 - Dynamic master-worker pool with poison pills (-n 6).

Run: mpiexec --oversubscribe -n 6 python3 lab14_dynamic_pool.py

Rank 0 schedules; ranks 1-5 factorize N_t by trial division. Speedup compares
the same 64 tasks run serially on rank 0 with the pool's wall time.

--- CAPTURED OUTPUT ---
$ mpiexec --oversubscribe -n 6 python3 lab14_dynamic_pool.py
=== Lab 4.4 dynamic pool ===
user=dimasaltynbek host=MacBook-Pro-Dimas.local S=4106176303 np=6
PIDs by rank: 0:15931, 1:15932, 2:15933, 3:15934, 4:15935, 5:15936
64 tasks verified; primes among them: 3
worker  tasks  busy CPU s  utilization
     1     13      0.0711       98.7%
     2     18      0.0632       87.7%
     3     10      0.0376       52.2%
     4     14      0.0374       51.9%
     5      9      0.0380       52.7%
serial   : 0.2371 s
parallel : 0.0720 s
speedup  : 3.29x with 5 workers
(exit code 0)
"""
import math
import time

from mpi4py import MPI

import common

TAG_WORK, TAG_STOP, TAG_RESULT = 1, 2, 3
TASKS = 64


def factorize(n):
    factors, d = [], 2
    while d <= math.isqrt(n):
        while n % d == 0:
            factors.append(d)
            n //= d
            if n == 1:
                return factors
        # test divisors up to sqrt of what is left
        limit = math.isqrt(n)
        d += 1 if d == 2 else 2
        while d <= limit and n % d:
            d += 2
    if n > 1:
        factors.append(n)
    return factors


comm = MPI.COMM_WORLD
rank, size = comm.Get_rank(), comm.Get_size()
common.require_size(comm, 6)
common.header(comm, "Lab 4.4 dynamic pool")
numbers = [10**12 + (common.S % 10**6) + t * 9973 for t in range(TASKS)]

if rank == 0:
    t0 = MPI.Wtime()
    serial = [factorize(n) for n in numbers]
    t_serial = MPI.Wtime() - t0
comm.Barrier()

if rank == 0:
    results, stats = {}, {w: [0, 0.0] for w in range(1, size)}
    t0 = MPI.Wtime()
    next_task = 0
    for w in range(1, size):
        comm.send((next_task, numbers[next_task]), dest=w, tag=TAG_WORK)
        next_task += 1
    while len(results) < TASKS:
        st = MPI.Status()
        comm.probe(source=MPI.ANY_SOURCE, tag=TAG_RESULT, status=st)
        w = st.Get_source()
        task, factors, cpu = comm.recv(source=w, tag=TAG_RESULT)
        results[task] = factors
        stats[w][0] += 1
        stats[w][1] += cpu
        if next_task < TASKS:
            comm.send((next_task, numbers[next_task]), dest=w, tag=TAG_WORK)
            next_task += 1
    t_par = MPI.Wtime() - t0
    for w in range(1, size):
        comm.send(None, dest=w, tag=TAG_STOP)

    assert all(results[t] == serial[t] and math.prod(results[t]) == numbers[t] for t in range(TASKS))
    print(f"{TASKS} tasks verified; primes among them: {sum(len(f) == 1 for f in serial)}")
    print(f"{'worker':>6} {'tasks':>6} {'busy CPU s':>11} {'utilization':>12}")
    for w, (count, busy) in stats.items():
        print(f"{w:>6} {count:>6} {busy:>11.4f} {busy / t_par:>11.1%}")
    print(f"serial   : {t_serial:.4f} s")
    print(f"parallel : {t_par:.4f} s")
    print(f"speedup  : {t_serial / t_par:.2f}x with {size - 1} workers")
else:
    while True:
        st = MPI.Status()
        msg = comm.recv(source=0, tag=MPI.ANY_TAG, status=st)
        if st.Get_tag() == TAG_STOP:
            break
        task, n = msg
        c0 = time.process_time()
        factors = factorize(n)
        comm.send((task, factors, time.process_time() - c0), dest=0, tag=TAG_RESULT)
