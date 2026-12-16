# VALID: Validation Architecture for Learning-based Investment Decisions

A 12-item validation checklist for financial machine learning — the tests a trading-strategy backtest must survive before you believe it.

**Score your own study in five minutes:** [orcajae.github.io/valid-framework](https://orcajae.github.io/valid-framework/#scorer) — the 12 items as an interactive scorer, plus the one-page checklist as a PDF.

## What stands

- The 12-item checklist is unchanged as a proposal.
- PBO thresholds are not test levels. Across 216 pre-registered designs, sets with equal means pass PBO < 0.20 in 3.1–23.7% of cases, and a set with one edge at an annual Sharpe ratio of 1.0 passes about as often as the same set with the edge removed (E17). Adding the probability of loss separates the two in the reference design, but its threshold does not hold a fixed level either (E18).
- Code, pre-registrations, and per-series outputs are public in this repository.

## See it catch an overfit strategy (30 seconds)

```bash
git clone https://github.com/orcajae/valid-framework.git && cd valid-framework
pip install -e ".[dev]"
python examples/worked_example.py    # mined strategy fails, honest one passes
```

The example mines 360 RSI configurations the wrong way, runs them and an honest SMA baseline through all 12 checklist items, and shows the mined winner collapsing out of sample. Everything is computed live on deterministic synthetic data.

## The checklist

Stage 1 (Statistical) is V1–V6: verifiable from the manuscript alone.
Stage 2 (Economic) is V7–V12: required before anything is traded.

| # | Item | Stage | Failure mode caught |
|---|---|---|---|
| V1 | Report prediction class distribution | 1 · Statistical | Bull bias |
| V2 | Test with and without class balancing | 1 · Statistical | Bull bias |
| V3 | Use temporal splitting only | 1 · Statistical | Temporal leakage |
| V4 | Apply CPCV with PBO | 1 · Statistical | Backtest overfitting |
| V5 | Report parameter-space variance, Var(SR_IS) | 1 · Statistical | PBO misinterpretation |
| V6 | Include permutation tests (≥100 shuffles) | 1 · Statistical | Spurious patterns |
| V7 | Report net performance with costs | 2 · Economic | Cost illusion |
| V8 | Cost sensitivity analysis | 2 · Economic | Cost illusion |
| V9 | Compare against simple baselines | 2 · Economic | Weak baselines |
| V10 | Evaluate in bear markets and regime transitions | 2 · Economic | Regime overfitting |
| V11 | Report trade frequency | 2 · Economic | Hidden turnover |
| V12 | Provide code for reproducibility | 2 · Economic | Irreproducibility |

For V4, report PBO as a description of the search, not as a pass-or-fail gate, and name the construction. A low PBO alone does not show that any configuration has a positive edge.

## Research record

| Entry | Study | Headline result |
|---|---|---|
| E14 | Pre-registered re-measurement | PBO on refitted CPCV splits almost never passes at 0.20, with or without a signal. |
| E15 | Pre-registered robustness study | Canonical CSCV passes 13.0–15.5% of demeaned series without a planted effect at PBO < 0.20. |
| E17 | PBO thresholds across 216 designs | False-pass rate at PBO < 0.20 is design-dependent: 3.1–23.7%. |
| E18 | Probability of loss and embargo | Combined screen separates an edge from the same set without it in the reference design (29.2% vs 2.6%), but the loss threshold does not hold a fixed level. |

Details, designs, and outputs: [CHANGELOG_CR.md](CHANGELOG_CR.md).

## Corrections

An earlier version of the accompanying paper reported empirical results that did not hold up under re-verification. Those results were withdrawn in October 2026, and the affected claims were re-measured under pre-registered designs (E14, E15, E17, E18). The checklist itself is unchanged as a proposal. Full record: [CHANGELOG_CR.md](CHANGELOG_CR.md), entries E12–E16.

## Statistics library

`valid/` implements the underlying statistics as plain, tested functions: CPCV, PBO, Deflated Sharpe Ratio, Var(SR_IS), Wilson and bootstrap confidence intervals, Bonferroni, Holm, Benjamini-Hochberg, Romano-Wolf stepdown, triple-barrier and CUSUM labeling, and a round-trip cost model.

## Reproduce

```bash
make reproduce-smoke   # minutes — CI tier, verifies the pipeline end-to-end
make reproduce         # deterministic synthetic tier, full Monte Carlo
make reproduce-real    # public Binance OHLCV via ccxt
```

See [REPRODUCE.md](REPRODUCE.md) for tier definitions and [KNOWN_ISSUES.md](KNOWN_ISSUES.md) before reading any number from the stored reference outputs.

## Repository structure

```text
valid-framework/
├── valid/                  # the library
├── examples/               # worked_example.py — the 30-second demo
├── experiments/            # pre-registered studies E14, E15, E17, E18
├── results/                # per-series outputs and reference outputs
├── notebooks/              # worked example + crypto backtesting starter kit
├── tests/                  # pytest suite
├── audit/                  # literature audit: withdrawn (see audit/README.md)
├── releases/               # downloadable 12-item checklist PDF
├── docker/                 # containerized reproduction
├── KNOWN_ISSUES.md         # code-level definition mismatches
└── CHANGELOG_CR.md         # every correction, E1–E18
```

Presented orally at the 9th Workshop on Machine Learning in Finance at KDD 2026 (KDD-MLF 2026), Jeju, August 2026.

## Citation

```bibtex
@article{kim2026valid,
  title={Beyond Accuracy: A Validation Framework for Machine Learning in Cryptocurrency Trading},
  author={Kim, Jaewook},
  journal={SSRN Electronic Journal},
  year={2026},
  url={https://ssrn.com/abstract=6508779},
  note={Most empirical results withdrawn in October 2026; see CHANGELOG_CR.md, E13 to E16}
}
```

## For traders

- **Backtesting checklist (PDF)** — the 12 items on one page: `releases/backtesting_checklist.pdf`
- **Crypto backtesting starter kit (notebook)** — fetch public data, build an SMA strategy, run the cost-sensitivity analysis
- **Worked example (notebook)** — watch the checklist catch a data-mined strategy

VALID Audit is open for new engagements. The audit template includes the reporting standard from E17–E18.

*Trading involves risk. Past performance does not guarantee future results.*

## License

MIT — see [LICENSE](LICENSE).
