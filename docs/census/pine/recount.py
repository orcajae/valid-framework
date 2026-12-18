"""Recount every number in SUMMARY.md from pine_915.csv. Standard library only: python3 recount.py"""
import csv
import math
from collections import Counter
from pathlib import Path

ISSUES = ["no_costs", "fills_on_signal_close", "future_data"]


def wilson(k, n, z=1.96):
    p = k / n
    d = 1 + z * z / n
    mid = (p + z * z / (2 * n)) / d
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return f"{100 * (mid - half):.1f}-{100 * (mid + half):.1f}%"


rows = list(csv.DictReader(open(Path(__file__).parent / "pine_915.csv", newline="")))
n = len(rows)
groups = {r["repo_group"] for r in rows}
assert len({r["id"] for r in rows}) == n
print(f"strategy files: {n} in {len(groups)} repositories")
for c in ISSUES:
    k = sum(r[c] == "true" for r in rows)
    g = len({r["repo_group"] for r in rows if r[c] == "true"})
    print(f"{c}: {k}/{n} ({100 * k / n:.1f}%, 95% CI {wilson(k, n)}); repositories with at least one: {g}/{len(groups)} ({100 * g / len(groups):.1f}%)")
    print(f"  status: {dict(Counter(r[c + '_status'] for r in rows))}")
