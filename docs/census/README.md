# Census of 626 public trading backtests: data and method

| File | Content |
|---|---|
| [census_626.csv](census_626.csv) | One row per repository: true/false and a status for each of four categories |
| [SUMMARY.md](SUMMARY.md) | Counts, shares, and how the union of 208 is computed |
| [recount.py](recount.py) | Recomputes every count from the CSV |
| [PROMPTS.md](PROMPTS.md) | Full text of both prompts |
| [pipeline/](pipeline) | The scripts that collected, packed and judged the code |

**Repository names are not in this folder.** The judgments were made by an AI and not confirmed by the authors, so the rows carry random IDs. The order is shuffled, and the evidence text is left out because it quotes code that can be searched.

## Sample

1. Seven GitHub repository searches on 2026-12-16 for Python repositories pushed after 2025-01-01. The queries are in `pipeline/collect_repos.py`. They returned 2,892 different repositories.
2. Kept: not a fork, at least one star, under 50 MB. 763 left.
3. All 763 were cloned. 755 had Python or notebook code, and 754 were judged (the model declined one).
4. 626 of the 754 contained a backtest or a performance evaluation. That is the denominator.

This is what GitHub search returned for those words. It is not a sample of all trading code.

## Judging

Both passes were done by the same AI model, Claude Opus 5.5 (`claude-opus-5-5`).

- **First pass.** The model read up to about 70,000 characters of the most backtest-related code per repository. It marked each category present, absent or unclear, and had to quote the lines.
- **Second pass.** A separate request with a different prompt tried to refute every "present". `true` in the CSV means present in the first pass **and** confirmed in the second.
- **Status columns.** `yes`: confirmed. `no`: judged absent. `unclear`: could not be decided from the code shown. `flagged_not_confirmed`: the first pass flagged it and the second did not confirm it. Every status except `yes` is `false`.
- **Calibration.** On 44 short test files written for this purpose, the first pass found all 26 planted mistakes and raised one false alarm. Real repositories are harder.
- **Check of 30 flags.** Six random first-pass flags per type were checked against the code **by an AI assistant (Claude), not by a person**, before the second-pass results were seen. One was checked from the quoted evidence only.

| Type | Checked | Held up |
|---|---|---|
| Future data | 6 | 5, and 1 only under some settings |
| Test data in training | 6 | 6 |
| Zero cost | 6 | 4, and 2 only in a side script or one of several backtests |
| Best of parameter search | 6 | 4, and 2 unclear |
| Fill at the same close (not one of the four) | 6 | all 6 the milder form |

**No person has reviewed these labels.**

A fifth category, filling an order at the same close the trade decision was based on, was judged too (92 of 626 confirmed). It was left out of the four after the check of 30 flags showed the milder form. That decision was made after seeing the check, not before.

## Limits

- Both passes and the check used models from one family, so they can share blind spots.
- Code that was not shown to the model was not judged. `unclear` is common: 181 repositories for future data, 139 for parameter search. False does not mean clean.
- Labels can also be wrong in the other direction. The second pass confirmed one flag that the check had rated conditional and one it had rated unclear.
- Two pairs of repositories contain identical Python files and are counted separately.
- A mistake in the code does not say how much the result changes.

## Reproduce

Recount from the CSV, standard library only:

```bash
python3 recount.py
```

Run the judging again. This needs the GitHub CLI, the `anthropic` package and a paid API key, and it downloads third-party code. Read the scripts first; nothing in them runs the downloaded code.

```bash
cd pipeline && mkdir -p data packs
python3 collect_repos.py
python3 -c "import json; d=json.load(open('data/repos_raw.json')); print('\n'.join(r['full_name'] for r in d if not r['fork'] and r['stargazers_count']>=1 and 0<r['size']<50000))" > data/targets.txt
zsh clone_all.sh
python3 pack_repo.py
python3 batch_submit.py      # first pass; wait until the batch has ended
python3 batch_collect.py
python3 verify_submit.py     # second pass; results stay in the API batch
```

A new run will not match row by row: the search results change daily and model answers vary. The original run can be checked row by row only against the private list of names and evidence.
