"""Build RESULTS.md tables from the measured logs (median of repetitions)."""
import json
import os
import statistics
from collections import defaultdict

from common import LOGDIR, ROOT, metrics


def fmt(v):
    return "—" if v is None else f"{v:.4f}"


out = ["# Results", ""]
for task in range(1, 5):
    path = os.path.join(LOGDIR, f"task{task}.jsonl")
    if not os.path.exists(path):
        continue
    groups = defaultdict(list)
    with open(path) as f:
        for line in f:
            r = json.loads(line)
            groups[(r.get("mode", ""), r["p"])].append(r)
    for mode in sorted({m for m, _ in groups}):
        t = {p: statistics.median(r["wall_s"] for r in rs)
             for (m, p), rs in groups.items() if m == mode}
        weak = mode == "weak"
        out += [f"## Task {task} {mode}", "",
                "| p | T(p), s | S(p) | E(p) | e (Karp-Flatt) | nvcsw | nivcsw |",
                "|---|---|---|---|---|---|---|"]
        for p in sorted(t):
            if weak:   # scaled speedup; serial fraction from Gustafson's law
                s = p * t[1] / t[p]
                eff, e = s / p, None if p == 1 else (p - s) / (p - 1)
            else:
                s, eff, e = metrics(t[1], t[p], p)
            last = groups[(mode, p)]
            nv = statistics.median(sum(w["nvcsw"] for w in r["workers"]) for r in last)
            ni = statistics.median(sum(w["nivcsw"] for w in r["workers"]) for r in last)
            out.append(f"| {p} | {t[p]:.3f} | {fmt(s)} | {fmt(eff)} | {fmt(e)} | {nv:.0f} | {ni:.0f} |")
        if weak:
            out += ["", "For weak scaling the last metric is the Gustafson serial fraction (p−S)/(p−1)."]
        out.append("")
with open(os.path.join(ROOT, "RESULTS.md" if LOGDIR.endswith("logs") else "RESULTS_smoke.md"), "w") as f:
    f.write("\n".join(out))
print("\n".join(out))
