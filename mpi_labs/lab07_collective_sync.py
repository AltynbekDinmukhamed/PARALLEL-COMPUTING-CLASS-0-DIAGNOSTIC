"""Lab 2.3 - Collective divergence deadlock (-n 4).

Run with plain Python (it launches mpiexec -n 4 itself):
    python3 lab07_collective_sync.py

Fault: a rank leaves the loop on its LOCAL residual, so it stops calling
allreduce while the others keep waiting for it. Collectives must be called by
every rank of the communicator.
Fix: every rank reduces first, then all take the same decision.
  LOR  - stop when any rank has converged (keeps the early-exit intent);
  LAND - stop when every rank has converged at least once (latched flag).
Rank 0's residual |sin(S)| never changes (rank * it = 0), so LAND can only
succeed if |sin(S)| < 0.05; otherwise it reaches the 499-iteration cap.

--- CAPTURED OUTPUT ---
$ python3 lab07_collective_sync.py
=== Lab 2.3 collective sync ===
user=dimasaltynbek host=MacBook-Pro-Dimas.local S=4106176303
first local convergence per rank: [None, 67, 211, 37]
predicted divergence: iteration 37, rank(s) [3]
running the FAULTY loop under a 3 s watchdog:
  rank 3 breaks at iteration 37 (res=0.028567)
result: HANG detected, job killed by watchdog
=== synchronized termination ===
user=dimasaltynbek host=MacBook-Pro-Dimas.local S=4106176303 np=4
PIDs by rank: 0:15869, 1:15870, 2:15871, 3:15872
  [LOR] it=  1 min=0.072763 max=0.937167 stop=False
  [LOR] it=  2 min=0.212781 max=0.977023 stop=False
  [LOR] it=  3 min=0.878555 max=0.997323 stop=False
  [LOR] it= 37 min=0.028567 max=0.979839 stop=True
LOR: converged; all ranks stopped at iteration 37; global residual min=0.02856662 max=0.97983883
  [LAND] it=  1 min=0.072763 max=0.937167 stop=False
  [LAND] it=  2 min=0.212781 max=0.977023 stop=False
  [LAND] it=  3 min=0.878555 max=0.997323 stop=False
  [LAND] it=499 min=0.504730 max=0.999884 stop=False
LAND: NOT converged (iteration cap); all ranks stopped at iteration 499; global residual min=0.50473007 max=0.99988352
(exit code 0)
"""
import faulthandler
import subprocess
import sys
import time

import numpy as np

import common

TOL, MAX_IT = 0.05, 499


def residual(rank, it):
    return float(abs(np.sin(common.S + rank * it)))


def child_faulty():
    from mpi4py import MPI
    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()
    comm.Barrier()
    faulthandler.dump_traceback_later(3.0, exit=True)
    for it in range(1, MAX_IT + 1):
        res = residual(rank, it)
        if res < TOL:
            print(f"  rank {rank} breaks at iteration {it} (res={res:.6f})", flush=True)
            time.sleep(10)  # it has left the loop; the others are now stuck
            break
        comm.allreduce(res, op=MPI.MAX)


def child_fixed():
    from mpi4py import MPI
    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()
    common.header(comm, "synchronized termination")
    for name, op in (("LOR", MPI.LOR), ("LAND", MPI.LAND)):
        latched, done = False, False
        for it in range(1, MAX_IT + 1):
            res = residual(rank, it)
            global_max = comm.allreduce(res, op=MPI.MAX)
            global_min = comm.allreduce(res, op=MPI.MIN)
            latched = latched or res < TOL
            flag = latched if name == "LAND" else res < TOL
            done = comm.allreduce(flag, op=op)
            if rank == 0 and (it <= 3 or done or it == MAX_IT):
                print(f"  [{name}] it={it:>3} min={global_min:.6f} max={global_max:.6f} stop={done}")
            if done:
                break
        iters = comm.gather(it, root=0)
        if rank == 0:
            assert len(set(iters)) == 1
            status = "converged" if done else "NOT converged (iteration cap)"
            print(f"{name}: {status}; all ranks stopped at iteration {it}; "
                  f"global residual min={global_min:.8f} max={global_max:.8f}")


def launch(mode):
    cmd = common.mpiexec_cmd(4) + [sys.executable, __file__, mode]
    return subprocess.run(cmd, capture_output=True, text=True, timeout=90)


def main():
    print(f"=== Lab 2.3 collective sync ===\nuser={common.USER} host={common.HOST} S={common.S}")
    firsts = [next((i for i in range(1, MAX_IT + 1) if residual(r, i) < TOL), None) for r in range(4)]
    print(f"first local convergence per rank: {firsts}")
    exits = [i for i in firsts if i is not None]
    if exits:
        k = min(exits)
        print(f"predicted divergence: iteration {k}, rank(s) {[r for r, i in enumerate(firsts) if i == k]}")
    print("running the FAULTY loop under a 3 s watchdog:")
    res = launch("faulty")
    print(res.stdout, end="")
    hung = "Timeout" in res.stderr
    if res.returncode and not hung:
        sys.exit(res.stderr)
    print("result: HANG detected, job killed by watchdog" if hung
          else "result: no hang for this seed (all ranks left together)")
    res = launch("fixed")
    print(res.stdout, end="")
    if res.returncode:
        sys.exit(res.stderr)


if __name__ == "__main__":
    if len(sys.argv) == 2:
        {"faulty": child_faulty, "fixed": child_fixed}[sys.argv[1]]()
    else:
        main()
