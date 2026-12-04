# Karp-Flatt empirical lab

Python 3.9+, standard library only, macOS/Linux.

    SCALE=0.02 ./run_all.sh   # quick check (logs_smoke/, not for submission)
    ./run_all.sh              # real measurements (logs/, RESULTS.md)

Close heavy apps and keep the laptop plugged in during the real run.
If a run takes under a few seconds at p=1, raise the size constants in the task file.

| File | Task |
|---|---|
| task1_mining.py | 1. Proof-of-work mining |
| task2_compress.py | 2. Compression pipeline |
| task3_contention.py | 3. Global lock vs. sharded locks |
| task4_scaling.py | 4. Strong and weak scaling |

Commit as you go, then record `git log --stat > git_log.txt`.
