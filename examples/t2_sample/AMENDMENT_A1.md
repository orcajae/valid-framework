# Amendment A1 to the Tier 2 sample review: PBO with its probability of loss

**What this is.** An addition to the demonstration in `PREREGISTRATION.md`, written on 17 December 2026, after the October run and its report were public. It is not a study, and none of its numbers are research findings. The original pre-registration, `run.py` and `results/` are not changed.

**Why.** Since the October run, the reporting standard used in VALID reviews treats PBO as a description of the search, not as a pass-or-fail check, and reports it with its construction and beside the probability of loss (the companion statistic of Bailey et al. 2017; valid-framework CHANGELOG_CR.md, E17 and E18). The October sample reported PBO and its construction but not the probability of loss. A1 adds it on the same 800 series.

**How it is registered.** This file and `run_a1.py` are committed to the public repository orcajae/valid-framework before `run_a1.py run` is started; `run_a1.py` refuses to start unless both are committed and unchanged. The commit and its time can be checked by anyone. What was known before this commit: every number in `results/` (October run), including G1 and mean PBO. No probability of loss of any registered series was computed, printed or stored before the commit; `run_a1.py selftest` uses fabricated counts only.

Author: Jaewook Kim.

## 1. Series and pipeline

The same 800 series (four arms × 200, the same seeds), pipeline, eight configurations and 18 bp round-trip cost as in `PREREGISTRATION.md`. `run_a1.py` imports the functions of `run.py` unchanged.

**Identity check (stop condition).** For every series, the recomputed number of CSCV splits K, the PBO count k, the number of test days and the reported configuration must equal the published `results/rows.csv`. If any differs, no A1 statistic is written and the run stops.

## 2. Statistics

On the same canonical CSCV as G1 (S = 16 contiguous blocks, all 12,870 splits, the eight configurations' test-period daily net P&L):

- **Loss count.** In each split, the out-of-sample Sharpe ratio of the configuration selected in-sample (the first argmax, the one whose rank PBO uses). The loss count is the number of splits in which it is below 0.
- **Probability of loss (PoL)** = loss count / K.
- **Mean out-of-sample Sharpe ratio of the in-sample best**, averaged over the K splits and annualised with √252 (descriptive).

## 3. Checks (run exactly as defined here)

| Check | Rule |
|---|---|
| G1L | PoL < 0.05 (exact: 20 × loss count < K) |
| G1C | G1 and G1L both pass: PBO < 0.20 and PoL < 0.05 |

The threshold 0.05 is the one used for the combined screen in E18. It is a demonstration choice, not a recommended level.

## 4. Decision rules

The rules of `PREREGISTRATION.md` section 4, unchanged: size within bound if N1 passes at most 15 of 200 (the same rule reported for N0, "drift kept"); adequate power if P2 passes at least 100 of 200; P1 without a verdict; 95% Wilson intervals.

## 5. Descriptive outputs (no verdict)

Per arm: mean PoL, and the mean out-of-sample Sharpe ratio of the in-sample best.

## Change log
