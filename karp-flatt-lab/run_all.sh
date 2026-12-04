#!/bin/sh
set -e
cd "$(dirname "$0")"
for f in task1_mining task2_compress task3_contention task4_scaling report; do python3 "$f.py"; done
