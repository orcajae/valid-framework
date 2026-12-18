# Census of 915 TradingView (Pine Script) strategies on GitHub: data and method

| File | Content |
|---|---|
| [pine_915.csv](pine_915.csv) | One row per strategy file: true/false and a status for three issues |
| [SUMMARY.md](SUMMARY.md) | Counts, shares and how each issue was checked |
| [recount.py](recount.py) | Recomputes every count from the CSV |
| [PROMPTS.md](PROMPTS.md) | Full text of the prompt |
| [pipeline/](pipeline) | The scripts that collected and judged the files, and the calibration files |

**Repository and file names are not in this folder.** The judgments were made by an AI and not confirmed by the authors, so the rows carry random IDs. `repo_group` is a random label that is the same for files from the same repository. The order is shuffled, and the evidence text is left out because it quotes code that can be searched.

Written up as research note RN-016: https://orcajae.github.io/backtest/research/tradingview-strategy-cost-census.html

## Sample

1. Nine GitHub code searches on 2026-12-16 for `.pine` files containing `strategy.entry` or `strategy.close`. The queries are in `pipeline/collect_pine.py`. They returned 2,487 files in 595 repositories, none of them forks.
2. Up to 3 random files per repository, so that no single repository dominates: 948 picked, 946 downloaded (`pipeline/fetch_pine.py`, seed 20261218).
3. The model marked 31 of the 946 as indicators with no strategy backtest. **915 strategy files in 576 repositories** are the denominator.

These are Pine Script files that people posted on GitHub. Most TradingView scripts live on TradingView itself and are not in this sample. GitHub code search returns at most about 1,000 results per query.

## Judging

One pass by Claude Opus 5.5 (`claude-opus-5-5`). There was no second model pass for these files.

- The model read each file with line numbers and marked each issue present, absent or unclear, quoting the lines.
- **Status columns.** `yes`: counted. `no`: judged absent. `unclear`: could not be decided from the file. For `future_data`, `conditional` means only with a non-default input and `rejected_in_check` means the check did not confirm it. For `no_costs`, `yes_not_set` means no commission or slippage words in the file and `yes_set_to_zero_or_blank` means they appear but the cost is zero, blank or commented out. Every status except `yes...` is `false`.
- **Calibration.** On 29 short test files written for this purpose (`pipeline/calib/`), the model found all 19 planted issues with no false alarm, including 4 files that use the correct way to read a higher timeframe. These test files are much simpler than real scripts.
- **Checks.** See SUMMARY.md. **No person has reviewed these labels.**

## Limits

- One model pass and an AI check from the same model family can share blind spots.
- Files, not strategies: a repository can hold drafts and copies of one script. Several future-data cases are copies of one widely shared template.
- `false` does not mean the script is sound. Only three issues were checked.
- An issue in the code does not say how much the result changes.

## Reproduce

Recount from the CSV, standard library only:

```bash
python3 recount.py
```

Run the judging again. This needs the GitHub CLI, the `anthropic` package and a paid API key, and it downloads third-party code. Nothing in the scripts runs the downloaded code. The scripts expect `pine_core.py`, `audit_core.py` and `pine_batch.py` one folder above a `pine/` folder:

```bash
mkdir -p run/pine && cp pipeline/*.py run/ && mv run/collect_pine.py run/fetch_pine.py run/make_calib_pine.py run/pine/
cd run/pine && python3 collect_pine.py && python3 fetch_pine.py && cd ..
python3 pine_batch.py submit && python3 pine_batch.py wait && python3 pine_batch.py collect
```

A new run will not match row by row: search results change daily and model answers vary. The original run can be checked row by row only against the private list of names and evidence.
