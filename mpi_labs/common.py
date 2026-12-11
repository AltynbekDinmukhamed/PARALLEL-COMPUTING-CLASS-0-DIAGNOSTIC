"""Shared helpers: machine-bound seed, trace header, mpiexec launcher."""
import getpass
import hashlib
import os
import shutil
import socket
import subprocess
import sys

USER = getpass.getuser()
HOST = socket.gethostname()
S = int(hashlib.sha256(f"{USER}@{HOST}".encode()).hexdigest()[:8], 16)


def header(comm, title):
    """Collective: rank 0 prints username, hostname, S and every rank's PID."""
    pids = comm.gather(os.getpid(), root=0)
    if comm.Get_rank() == 0:
        print(f"=== {title} ===")
        print(f"user={USER} host={HOST} S={S} np={comm.Get_size()}")
        print("PIDs by rank: " + ", ".join(f"{r}:{p}" for r, p in enumerate(pids)), flush=True)


def require_size(comm, *allowed):
    if comm.Get_size() not in allowed:
        if comm.Get_rank() == 0:
            print(f"Run with -n {' or '.join(map(str, allowed))}", file=sys.stderr)
        sys.exit(1)


def mpiexec_cmd(n, *extra):
    """Build an mpiexec prefix; --oversubscribe exists only in Open MPI."""
    exe = shutil.which("mpiexec") or shutil.which("mpirun")
    if exe is None:
        sys.exit("mpiexec not found: install Open MPI (macOS: brew install open-mpi)")
    ver = subprocess.run([exe, "--version"], capture_output=True, text=True).stdout
    over = ["--oversubscribe"] if ("Open MPI" in ver or "OpenRTE" in ver) else []
    return [exe, *over, *extra, "-n", str(n)]
