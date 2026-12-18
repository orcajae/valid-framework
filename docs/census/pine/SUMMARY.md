# Summary: 915 TradingView (Pine Script) strategies posted on GitHub

Unit: one strategy file. Sample: 915 strategy files from 576 public GitHub repositories, collected 2026-12-16. Judged by one AI model pass. Every number below is recomputed by `recount.py` from `pine_915.csv`.

| Issue | Strategy files (n=915) | 95% CI | Repositories with at least one (n=576) |
|---|---|---|---|
| No costs: no commission and no slippage | 475 (51.9%) | 48.7–55.1% | 316 (54.9%) |
| Fills at the close of the bar that gave the signal (milder) | 155 (16.9%) | 14.6–19.5% | 122 (21.2%) |
| Future data: a higher-timeframe value read before that bar closed | 20 (2.2%) | 1.4–3.4% | 16 (2.8%) |

## No costs, in detail

- 416 of the 475 do not mention commission or slippage at all, so TradingView's default of zero applies.
- 59 mention them, but the model judged the cost to be zero: set to 0, left without a value, or commented out.
- 5 files were judged `unclear` and are not counted.

## How these were checked

- **No costs** and **fills at the close** were compared with a plain text search of each file. Fills at the close: the model and the search agreed on all 915. No costs: the text search alone finds the 416 with no cost words; it cannot tell a zero from a real cost in the other 59.
- **Future data:** the model flagged 24. Each was read again against the code by an AI assistant (Claude), **not by a person**. 20 held, 2 only with a non-default setting, and 2 were a different problem (Renko or Heikin-Ashi prices, which give fills that cannot happen). Only the 20 are counted.

95% intervals are Wilson intervals. Files from the same repository are not independent, so the file-level intervals are somewhat too narrow.
