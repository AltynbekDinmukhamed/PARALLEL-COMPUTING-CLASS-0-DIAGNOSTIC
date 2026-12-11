"""Lab 1.2 - Eager limit threshold and the head-to-head Send deadlock (-n 2).

Run with plain Python (it launches mpiexec -n 2 itself):
    python3 lab02_eager_probe.py

Both ranks call blocking Send before Recv. Small messages are buffered by the
library (eager protocol) so Send returns; large ones use rendezvous, where
Send waits for a matching Recv that is never posted: deadlock. Each probe runs
in a child job with a 2 s watchdog (started after MPI init, so slow start-up
is not mistaken for a hang). The limit depends on the MPI library and
transport, and includes protocol headers, so it is not a round number.
Sendrecv posts both directions together and cannot deadlock here.

--- CAPTURED OUTPUT ---
$ python3 lab02_eager_probe.py
=== Lab 1.2 eager probe ===
user=dimasaltynbek host=MacBook-Pro-Dimas.local S=4106176303
  k=12 N=    4096 bytes=    32768: DEADLOCK
  k= 7 N=     128 bytes=     1024: completes
  k= 9 N=     512 bytes=     4096: DEADLOCK
  k= 8 N=     256 bytes=     2048: completes
Largest payload that completes: 4016 bytes
Smallest payload that deadlocks: 4017 bytes  <-- exact boundary
=== Sendrecv verification, N=512 int64 ===
user=dimasaltynbek host=MacBook-Pro-Dimas.local S=4106176303 np=2
PIDs by rank: 0:15006, 1:15007
rank 0: sha256=0220d51cf75a42d753e10a2f7f31c9e1... match=True
rank 1: sha256=64d6cc76b5d652d51ea3636a847182b0... match=True
(exit code 0)
"""
import faulthandler
import hashlib
import subprocess
import sys

import numpy as np

import common


def child_probe(nbytes):
    from mpi4py import MPI
    comm = MPI.COMM_WORLD
    peer = 1 - comm.Get_rank()
    out = np.zeros(nbytes, dtype=np.uint8)
    inp = np.empty(nbytes, dtype=np.uint8)
    comm.Barrier()
    faulthandler.dump_traceback_later(2.0, exit=True)
    comm.Send(out, dest=peer, tag=10)
    comm.Recv(inp, source=peer, tag=10)
    comm.Barrier()
    faulthandler.cancel_dump_traceback_later()
    if comm.Get_rank() == 0:
        print("PROBE_OK", flush=True)


def child_sendrecv(n):
    from mpi4py import MPI
    comm = MPI.COMM_WORLD
    rank, peer = comm.Get_rank(), 1 - comm.Get_rank()
    common.header(comm, f"Sendrecv verification, N={n} int64")
    out = np.full(n, common.S + rank, dtype=np.int64)
    inp = np.empty(n, dtype=np.int64)
    comm.Sendrecv(out, dest=peer, sendtag=10, recvbuf=inp, source=peer, recvtag=10)
    got = hashlib.sha256(inp.tobytes()).hexdigest()
    exp = hashlib.sha256(np.full(n, common.S + peer, dtype=np.int64).tobytes()).hexdigest()
    ok = comm.gather((rank, got, got == exp), root=0)
    if rank == 0:
        for r, digest, match in ok:
            print(f"rank {r}: sha256={digest[:32]}... match={match}")
        assert all(m for _, _, m in ok), "checksum mismatch"


def launch(*args):
    cmd = common.mpiexec_cmd(2) + [sys.executable, __file__, *map(str, args)]
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=60)
    except subprocess.TimeoutExpired:
        return subprocess.CompletedProcess(cmd, 124, "", "outer timeout")


def completes(nbytes):
    res = launch("probe", nbytes)
    if "PROBE_OK" in res.stdout:
        return True
    if "Timeout" in res.stderr or res.returncode == 124:
        return False
    sys.exit(f"probe failed for another reason:\n{res.stderr}")


def main():
    print(f"=== Lab 1.2 eager probe ===\nuser={common.USER} host={common.HOST} S={common.S}")
    assert completes(8), "even 8 bytes deadlocks: check the MPI installation"

    # Step 1: binary search over N = 2**k int64 elements, k = 4..20
    lo, hi, first_bad = 4, 20, None
    while lo <= hi:
        k = (lo + hi) // 2
        ok = completes(8 * 2**k)
        print(f"  k={k:>2} N={2**k:>8} bytes={8 * 2**k:>9}: {'completes' if ok else 'DEADLOCK'}", flush=True)
        if ok:
            lo = k + 1
        else:
            first_bad, hi = k, k - 1

    if first_bad is None:
        print("No deadlock up to 8 MiB: this MPI build/transport buffers all tested sizes.")
        n_big = 2**20
    else:
        # Step 2: refine to the exact byte
        good, bad = 8, 8 * 2**first_bad
        while bad - good > 1:
            mid = (good + bad) // 2
            if completes(mid):
                good = mid
            else:
                bad = mid
        print(f"Largest payload that completes: {good} bytes")
        print(f"Smallest payload that deadlocks: {bad} bytes  <-- exact boundary")
        n_big = 2**first_bad

    res = launch("sendrecv", n_big)
    print(res.stdout, end="")
    if res.returncode:
        sys.exit(res.stderr)


if __name__ == "__main__":
    if len(sys.argv) == 3:
        {"probe": child_probe, "sendrecv": child_sendrecv}[sys.argv[1]](int(sys.argv[2]))
    else:
        main()
