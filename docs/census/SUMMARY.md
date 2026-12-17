# Census summary: 626 public trading backtests

Data: [census_626.csv](census_626.csv). Method and limits: [README.md](README.md). Collected 2026-12-16.

| Category | Column | Repositories | Share of 626 | 95% interval |
|---|---|---|---|---|
| Future data used to choose a position | `future_data` | 42 | 6.7% | 5.0-8.9% |
| No trading costs in the reported result | `zero_cost` | 144 | 23.0% | 19.9-26.5% |
| Test data in training | `test_data_in_training` | 24 | 3.8% | 2.6-5.6% |
| Best result of a parameter search reported, no held-out test | `best_of_parameter_search` | 53 | 8.5% | 6.5-10.9% |
| **Any of the four** | `any_of_four` | **208** | **33.2%** | 29.6-37.0% |

Intervals are Wilson intervals. They cover sampling error only, not errors in the judging.

## How the union is counted

A repository counts once if at least one of the four columns is `true`. The four counts add up to 263 because some repositories have more than one mistake.

| Step | Count |
|---|---|
| Sum of the four categories | 263 |
| minus repositories in each pair of categories, summed over the pairs | -59 |
| plus repositories in each group of three, summed over the groups | +4 |
| minus repositories in all four | 0 |
| **Union** | **208** |

Another route to the same number: future data or test data in training, 63; zero cost, 144; in both of those groups, 27; so 63 + 144 - 27 = 180. A further 28 repositories have only the parameter-search mistake. 180 + 28 = 208.

`python3 recount.py` recomputes all of this from the CSV.

## What the number means

208 of 626 repositories had at least one mistake that **can** make a backtest look better than it would trade. It does not mean that 208 results were shown to be inflated. Three repositories were fixed and run again; the rest were not.
