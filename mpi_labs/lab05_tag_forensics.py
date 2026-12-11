"""Lab 2.1 - Wildcard tag collision (-n 5).

Run: mpiexec --oversubscribe -n 5 python3 lab05_tag_forensics.py

Fault: recv(ANY_SOURCE, ANY_TAG) takes whatever arrives first. MPI keeps order
only between one sender and one receiver, not across senders, so a fast
worker's phase-2 message can overtake a slow worker's phase-1 message and
"step < 4 means phase 1" aggregation is corrupted.
Fix: collect phase by phase; probe(ANY_SOURCE, tag=phase) still accepts workers
in any order, and recv then names the probed source and tag.
A seeded random delay (0-5 ms) is added to make the race observable.

--- CAPTURED OUTPUT ---
$ mpiexec --oversubscribe -n 5 python3 lab05_tag_forensics.py
=== Lab 2.1 tag forensics ===
user=dimasaltynbek host=MacBook-Pro-Dimas.local S=4106176303 np=5
PIDs by rank: 0:15029, 1:15030, 2:15031, 3:15032, 4:15033
trial  0: (src,phase) [(1, 1), (3, 1), (3, 2), (1, 2), (4, 1), (2, 1), (2, 2), (4, 2)]  phase-2 in step 1: 2
trial  1: (src,phase) [(3, 1), (1, 1), (2, 1), (4, 1), (3, 2), (4, 2), (1, 2), (2, 2)]  phase-2 in step 1: 0
trial  2: (src,phase) [(3, 1), (4, 1), (2, 1), (1, 1), (4, 2), (3, 2), (1, 2), (2, 2)]  phase-2 in step 1: 0
trial  3: (src,phase) [(1, 1), (4, 1), (2, 1), (3, 1), (4, 2), (1, 2), (3, 2), (2, 2)]  phase-2 in step 1: 0
trial  4: (src,phase) [(4, 1), (4, 2), (2, 1), (1, 1), (2, 2), (3, 1), (1, 2), (3, 2)]  phase-2 in step 1: 1
trial  5: (src,phase) [(4, 1), (2, 1), (4, 2), (3, 1), (1, 1), (2, 2), (1, 2), (3, 2)]  phase-2 in step 1: 1
trial  6: (src,phase) [(1, 1), (2, 1), (2, 2), (4, 1), (4, 2), (3, 1), (3, 2), (1, 2)]  phase-2 in step 1: 1
trial  7: (src,phase) [(1, 1), (3, 1), (2, 1), (2, 2), (1, 2), (4, 1), (4, 2), (3, 2)]  phase-2 in step 1: 1
trial  8: (src,phase) [(1, 1), (4, 1), (3, 1), (1, 2), (2, 1), (3, 2), (4, 2), (2, 2)]  phase-2 in step 1: 1
trial  9: (src,phase) [(1, 1), (2, 1), (4, 1), (1, 2), (3, 1), (4, 2), (2, 2), (3, 2)]  phase-2 in step 1: 1
trial 10: (src,phase) [(1, 1), (2, 1), (4, 1), (3, 1), (1, 2), (3, 2), (4, 2), (2, 2)]  phase-2 in step 1: 0
trial 11: (src,phase) [(3, 1), (1, 1), (3, 2), (4, 1), (2, 1), (1, 2), (4, 2), (2, 2)]  phase-2 in step 1: 1
trial 12: (src,phase) [(4, 1), (2, 1), (3, 1), (1, 1), (4, 2), (2, 2), (3, 2), (1, 2)]  phase-2 in step 1: 0
trial 13: (src,phase) [(1, 1), (1, 2), (3, 1), (2, 1), (4, 1), (4, 2), (2, 2), (3, 2)]  phase-2 in step 1: 1
trial 14: (src,phase) [(2, 1), (3, 1), (4, 1), (1, 1), (4, 2), (3, 2), (2, 2), (1, 2)]  phase-2 in step 1: 0
trial 15: (src,phase) [(2, 1), (1, 1), (3, 1), (4, 1), (2, 2), (3, 2), (1, 2), (4, 2)]  phase-2 in step 1: 0
trial 16: (src,phase) [(3, 1), (3, 2), (2, 1), (4, 1), (1, 1), (2, 2), (4, 2), (1, 2)]  phase-2 in step 1: 1
trial 17: (src,phase) [(2, 1), (3, 1), (1, 1), (4, 1), (3, 2), (2, 2), (1, 2), (4, 2)]  phase-2 in step 1: 0
trial 18: (src,phase) [(4, 1), (1, 1), (4, 2), (3, 1), (1, 2), (3, 2), (2, 1), (2, 2)]  phase-2 in step 1: 1
trial 19: (src,phase) [(2, 1), (1, 1), (3, 1), (1, 2), (4, 1), (3, 2), (2, 2), (4, 2)]  phase-2 in step 1: 1
FAULTY: 12/20 trials corrupted; 13/80 phase-1 slots taken by phase-2 messages
phase 1 (arrival order [1, 3, 4, 2]): {1: 4106176404, 2: 4106176504, 3: 4106176604, 4: 4106176704}
phase 2 (arrival order [1, 3, 4, 2]): {1: 4106176405, 2: 4106176505, 3: 4106176605, 4: 4106176705}
FIXED: 20/20 trials reconstructed both phases correctly
(exit code 0)
"""
import random
import time

from mpi4py import MPI

import common

comm = MPI.COMM_WORLD
rank, size = comm.Get_rank(), comm.Get_size()
common.require_size(comm, 5)
common.header(comm, "Lab 2.1 tag forensics")
S, TRIALS, WORKERS = common.S, 20, size - 1


def send_phases(trial):
    jitter = random.Random(S + rank * 1000 + trial)
    for phase in (1, 2):
        time.sleep(jitter.random() * 0.005)
        comm.send(S + rank * 100 + phase, dest=0, tag=phase)


# --- faulty version ---
bad_trials = bad_msgs = 0
for trial in range(TRIALS):
    comm.Barrier()
    if rank == 0:
        order = []
        for _ in range(2 * WORKERS):
            st = MPI.Status()
            comm.recv(source=MPI.ANY_SOURCE, tag=MPI.ANY_TAG, status=st)
            order.append((st.Get_source(), st.Get_tag()))
        early = sum(1 for _, tag in order[:WORKERS] if tag == 2)
        bad_trials += early > 0
        bad_msgs += early
        print(f"trial {trial:>2}: (src,phase) {order}  phase-2 in step 1: {early}")
    else:
        send_phases(trial)

if rank == 0:
    print(f"FAULTY: {bad_trials}/{TRIALS} trials corrupted; "
          f"{bad_msgs}/{TRIALS * WORKERS} phase-1 slots taken by phase-2 messages")

# --- repaired version ---
for trial in range(TRIALS):
    comm.Barrier()
    if rank == 0:
        for phase in (1, 2):
            got = {}
            for _ in range(WORKERS):
                st = MPI.Status()
                comm.probe(source=MPI.ANY_SOURCE, tag=phase, status=st)
                src = st.Get_source()
                got[src] = comm.recv(source=src, tag=phase)
            assert got == {w: S + w * 100 + phase for w in range(1, size)}
            if trial == 0:
                print(f"phase {phase} (arrival order {list(got)}): {dict(sorted(got.items()))}")
    else:
        send_phases(trial)

if rank == 0:
    print(f"FIXED: {TRIALS}/{TRIALS} trials reconstructed both phases correctly")
