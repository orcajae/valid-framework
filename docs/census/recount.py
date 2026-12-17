"""Recount every number in SUMMARY.md from census_626.csv. Standard library only: python3 recount.py"""
import csv
import math
from itertools import combinations
from pathlib import Path

CATEGORIES = ["future_data", "zero_cost", "test_data_in_training", "best_of_parameter_search"]


def wilson(k, n, z=1.96):
    p = k / n
    d = 1 + z * z / n
    mid = (p + z * z / (2 * n)) / d
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return f"{100 * (mid - half):.1f}-{100 * (mid + half):.1f}%"


rows = list(csv.DictReader(open(Path(__file__).parent / "census_626.csv", newline="")))
sets = {c: {r["id"] for r in rows if r[c] == "true"} for c in CATEGORIES}
n = len(rows)
assert len({r["id"] for r in rows}) == n
print(f"repositories with a backtest: {n}")
for c, s in sets.items():
    print(f"{c}: {len(s)} ({100 * len(s) / n:.1f}%, 95% CI {wilson(len(s), n)})")

union = set().union(*sets.values())
total = 0
for size in range(1, 5):
    part = sum(len(set.intersection(*(sets[c] for c in combo))) for combo in combinations(CATEGORIES, size))
    print(f"sum over groups of {size}: {part}")
    total += part if size % 2 else -part
assert total == len(union) == sum(r["any_of_four"] == "true" for r in rows)
print(f"any of the four (union): {len(union)} ({100 * len(union) / n:.1f}%, 95% CI {wilson(len(union), n)})")
