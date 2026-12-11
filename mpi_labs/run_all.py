"""Run every lab on THIS machine, save logs/ and paste output into docstrings.

    python3 run_all.py          # all labs
    python3 run_all.py 1 3      # only labs 1 and 3
"""
import glob
import os
import re
import subprocess
import sys

import common

HERE = os.path.dirname(os.path.abspath(__file__))
NP = {1: [6], 2: [None], 3: [4], 4: [8], 5: [5], 6: [3, 5, 7], 7: [None],
      8: [6], 9: [8], 10: [6], 11: [2], 12: [8], 13: [4], 14: [6]}
MARK = "\n--- CAPTURED OUTPUT ---\n"


def run(script, n, *extra):
    cmd = [sys.executable, script] if n is None else common.mpiexec_cmd(n, *extra) + [sys.executable, script]
    shown = " ".join(["python3" if c == sys.executable else os.path.basename(c) for c in cmd])
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
        out, code = p.stdout + (p.stderr if p.returncode else ""), p.returncode
    except subprocess.TimeoutExpired:
        out, code = "TIMEOUT\n", 124
    return f"$ {shown}\n{out}(exit code {code})\n", code


def paste(script, text):
    """Replace the captured-output section at the end of the module docstring."""
    with open(script, encoding="utf-8") as f:
        src = f.read()
    end = src.index('"""', 3)
    doc = src[3:end].split(MARK)[0].rstrip()
    safe = text.replace("\\", "/").replace('"""', "'''")
    with open(script, "w", encoding="utf-8") as f:
        f.write('"""' + doc + "\n" + MARK + safe + src[end:])


def main():
    os.chdir(HERE)
    os.makedirs("logs", exist_ok=True)
    wanted = [int(a) for a in sys.argv[1:]] or sorted(NP)
    failed = []
    for i in wanted:
        script = glob.glob(f"lab{i:02d}_*.py")[0]
        print(f"--- {script}", flush=True)
        runs = [run(script, n) for n in NP[i]]
        text = "".join(t for t, _ in runs)
        if any(c for _, c in runs):
            failed.append(script)
        if i == 1:
            # second run with core binding; the workbook also allows --map-by slot
            bound, code = run(script, 6, "--bind-to", "core:overload-allowed")
            text += bound
            if code:
                fallback, code = run(script, 6, "--map-by", "slot")
                text += fallback
                if code:
                    failed.append(script)
        print(text)
        with open(f"logs/lab{i:02d}.log", "w", encoding="utf-8") as f:
            f.write(text)
        paste(script, re.sub(r"\n{3,}", "\n\n", text))
    print("FAILED: " + ", ".join(failed) if failed else "All requested labs finished successfully.")
    sys.exit(bool(failed))


if __name__ == "__main__":
    main()
