"""Amendment A1 to the VALID Tier 2 sample review: PBO with its probability of loss (AMENDMENT_A1.md).

Uses run.py unchanged (same series, pipeline, configurations, cost and CSCV). Adds, per series, the loss count
(splits in which the in-sample best has an out-of-sample Sharpe ratio below 0), the checks G1L (PoL < 0.05) and
G1C (PBO < 0.20 and PoL < 0.05), and descriptive means. Synthetic data only; not a study.

usage (python3 -I -B, at most 2 workers):
  run_a1.py selftest                    decision rules on fabricated counts
  run_a1.py run --out OUT [--workers 2] the registered A1 run (refuses unless both files are committed and unchanged)
  run_a1.py summarize --out OUT         decision_a1.json from rows_a1.csv
"""
import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse  # noqa: E402
import math  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from multiprocessing import Pool  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import run as base  # noqa: E402

AMEND = os.path.join(HERE, "AMENDMENT_A1.md")
PUBLISHED = os.path.join(HERE, "results", "rows.csv")
ARMS = base.ARMS
REPS = base.REPS
CHECKS = ("G1L", "G1C")


def cscv_loss(R, S):
    """Canonical CSCV as in run.cscv_pbo, plus the loss count and the mean out-of-sample Sharpe ratio of the
    in-sample best (annualised). Returns (K, k, loss, mean_oos_sharpe_ann)."""
    blocks = np.array_split(np.arange(R.shape[0]), S)
    n = np.array([len(b) for b in blocks], dtype=float)
    s1 = np.stack([R[b].sum(0) for b in blocks])
    s2 = np.stack([(R[b] ** 2).sum(0) for b in blocks])
    ind = base.halves(S)

    def sr(J):
        nn = (J @ n)[:, None]
        m = (J @ s1) / nn
        return m / (np.sqrt(np.maximum((J @ s2) / nn - m * m, 0.0)) + base.EPS)

    isr, osr = sr(ind), sr(1.0 - ind)
    K, M = isr.shape
    best = isr.argmax(1)
    ob = osr[np.arange(K), best]
    rank = (osr < ob[:, None]).sum(1) + ((osr == ob[:, None]).sum(1) + 1) / 2
    wv = rank / (M + 1)
    k = int(np.sum(np.log(wv / (1 - wv)) <= 0))
    return K, k, int(np.sum(ob < 0)), float(ob.mean() * math.sqrt(252))


def evaluate(args):
    arm, rep = args
    r, x = base.series(arm, rep)
    F, y, usable = base.design(r, x)
    probs, oos = [], None
    for cfg in base.CONFIGS:
        oos, p = base.walk_forward(F, y, usable, cfg)
        probs.append(p)
    R = np.column_stack([base.pnl(r, oos, probs[i], base.CONFIGS[i][2], base.COST) for i in range(len(base.CONFIGS))])
    sh = [base.sharpe(R[:, i]) for i in range(R.shape[1])]
    sel = int(np.argmax(sh))
    K, k, loss, mo = cscv_loss(R, base.S_CSCV)
    g1 = 5 * k < K
    g1l = 20 * loss < K
    return {"arm": arm, "rep": rep, "n_oos": len(oos), "sel_config": "%s|C=%s|band=%s" % base.CONFIGS[sel],
            "pbo_K": K, "pbo_k": k, "loss": loss, "mean_oos_sharpe_best": round(mo, 6),
            "G1": int(g1), "G1L": int(g1l), "G1C": int(g1 and g1l)}


def selftest(quiet=False):
    t = [(20 * 643 < 12870) is True, (20 * 644 < 12870) is False,             # PoL < 0.05 at the boundary
         base.size_verdict(15) == "size within bound", base.power_verdict(100) == "adequate power"]
    R = np.random.default_rng([0, 1]).standard_normal((536, 8)) * 0.01       # fabricated, development only
    K, k = base.cscv_pbo(R, 16)
    K2, k2, loss, _ = cscv_loss(R, 16)
    t.append((K, k) == (K2, k2))
    # direct loop over splits on a small S, for the loss count
    from itertools import combinations
    S = 8
    blocks = np.array_split(np.arange(R.shape[0]), S)
    direct = 0
    cs = list(combinations(range(S), S // 2))
    for c in cs:
        i_in = np.concatenate([blocks[j] for j in c])
        i_out = np.concatenate([blocks[j] for j in range(S) if j not in c])
        s_in = R[i_in].mean(0) / (R[i_in].std(0) + base.EPS)
        s_out = R[i_out].mean(0) / (R[i_out].std(0) + base.EPS)
        direct += int(s_out[int(np.argmax(s_in))] < 0)
    t.append(cscv_loss(R, S)[2] == direct and cscv_loss(R, S)[0] == len(cs))
    ok = all(t)
    if not quiet:
        print("SELFTEST", "PASS" if ok else "FAIL", t)
    return ok


def summarize(out):
    rows = pd.read_csv(os.path.join(out, "rows_a1.csv"))
    base.need(len(rows) == REPS * len(ARMS), "rows %d" % len(rows))
    dec = {"amendment_sha256": base.sha256(AMEND), "run_a1_py_sha256": base.sha256(os.path.abspath(__file__)),
           "rows_a1_sha256": base.sha256(os.path.join(out, "rows_a1.csv")), "gates": {}, "verdicts": {},
           "descriptive": {}}
    for g in CHECKS:
        dec["gates"][g] = {}
        for arm in ARMS:
            k = int(rows.loc[rows.arm == arm, g].sum())
            lo, hi = base.wilson(k, REPS)
            dec["gates"][g][arm] = {"k": k, "n": REPS, "rate": k / REPS, "wilson95": [lo, hi]}
        dec["verdicts"][g] = {
            "size_N1": base.size_verdict(dec["gates"][g]["N1"]["k"]),
            "size_N0_drift_kept": base.size_verdict(dec["gates"][g]["N0"]["k"]),
            "power_P2": base.power_verdict(dec["gates"][g]["P2"]["k"]),
        }
    dec["descriptive"]["mean_PoL"] = {arm: float((rows.loss / rows.pbo_K)[rows.arm == arm].mean()) for arm in ARMS}
    dec["descriptive"]["mean_oos_sharpe_best"] = {arm: float(rows.mean_oos_sharpe_best[rows.arm == arm].mean())
                                                  for arm in ARMS}
    base.write_json(os.path.join(out, "decision_a1.json"), dec)
    for g in CHECKS:
        print(g, {a: dec["gates"][g][a]["k"] for a in ARMS}, dec["verdicts"][g])
    return dec


def cmd_run(out, workers):
    for f in ("AMENDMENT_A1.md", "run_a1.py", "run.py", "PREREGISTRATION.md"):
        base.need(base.git("ls-files", "--error-unmatch", f).returncode == 0, "%s is not committed" % f)
    base.need(base.git("diff", "--quiet", "HEAD", "--", "AMENDMENT_A1.md", "run_a1.py", "run.py",
                       "PREREGISTRATION.md").returncode == 0, "a registered file differs from the committed version")
    commit = base.git("log", "-1", "--format=%H", "--", "AMENDMENT_A1.md").stdout.strip()
    base.need(selftest(quiet=True), "selftest failed")
    lock = os.path.join(out, "lock_a1.json")
    rec = {"amendment_commit": commit, "amendment_sha256": base.sha256(AMEND),
           "run_a1_py_sha256": base.sha256(os.path.abspath(__file__)), "start": base.now(), "workers": workers,
           "versions": {"python": sys.version.split()[0], "numpy": np.__version__, "pandas": pd.__version__}}
    os.makedirs(out, exist_ok=True)
    base.need(not os.path.exists(lock), "lock_a1.json exists: this output folder was already used")
    base.write_json(lock, rec)
    t0 = time.time()
    tasks = [(arm, rep) for arm in ARMS for rep in range(REPS)]
    with Pool(workers) as pool:
        rows = list(pool.imap(evaluate, tasks, chunksize=4))
    df = pd.DataFrame(rows)
    pub = pd.read_csv(PUBLISHED)
    key = ["arm", "rep", "n_oos", "sel_config", "pbo_K", "pbo_k", "G1"]
    same = df[key].reset_index(drop=True).equals(pub[key].reset_index(drop=True))
    if not same:
        rec.update(end=base.now(), identity="FAIL")
        base.write_json(os.path.join(out, "run_log_a1.json"), rec)
        base.need(False, "identity check failed: no A1 statistic written")
    df.to_csv(os.path.join(out, "rows_a1.csv"), index=False)
    rec.update(end=base.now(), wall_s=round(time.time() - t0, 1), rows=len(df), identity="PASS",
               rows_a1_sha256=base.sha256(os.path.join(out, "rows_a1.csv")))
    base.write_json(os.path.join(out, "run_log_a1.json"), rec)
    summarize(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["selftest", "run", "summarize"])
    ap.add_argument("--out", default=None)
    ap.add_argument("--workers", type=int, default=2)
    a = ap.parse_args()
    base.need(1 <= a.workers <= 2, "1 or 2 workers")
    if a.cmd == "selftest":
        sys.exit(0 if selftest() else 1)
    base.need(a.out, "--out is required")
    {"run": lambda: cmd_run(a.out, a.workers), "summarize": lambda: summarize(a.out)}[a.cmd]()


if __name__ == "__main__":
    main()
