# Prompts used in the census

Model for both passes: `claude-opus-5-5`, effort high, Message Batches API, structured output. Code was sent with line numbers, up to about 70,000 characters per repository.

Mapping to the CSV: L1 = future_data, L3 = test_data_in_training, L4 = zero_cost, L5 = best_of_parameter_search. L2 (fill at the same close) was judged but is not part of the four categories.

## First pass, system prompt

```text
You audit trading backtest code for specific, checkable leakage and cost errors.
For each issue L1-L5 decide:
- "present": the code clearly does it in the path that produces reported performance. Quote the exact line(s) with line numbers.
- "absent": the code clearly avoids it, or the issue cannot arise in this code.
- "unclear": you cannot tell from the code shown (missing files, ambiguous flow).
Rules:
- Judge only the code given. Do not guess about files you were not shown.
- A forward shift used only for the label/target or for next-bar PnL of an already-lagged position is correct, not a leak.
- Prefer "unclear" over "present" when the evidence is not in the code. Precision matters more than recall.
- If the code contains no backtest or performance evaluation at all, set is_backtest=false and mark all issues "absent".
Issues:
L1: Future data in a signal or feature (e.g. shift(-k), iloc[i+1], centered windows, forward returns) used to decide a position. A forward-shifted series used ONLY as the prediction target/label, or to compute the PnL of a position decided earlier, is NOT L1.
L2: Same-bar execution: the position is taken on the same bar whose close produced the signal, with no lag (e.g. pos = sig then pos * returns of that same bar). Not L2 if the position is lagged (shift(1)) or returns are explicitly next-bar.
L3: Information from the test period leaks into training: scaler/normalizer/model/feature selection fit on the full dataset before a temporal split, or a shuffled/random train-test split on time series.
L4: Reported performance has no trading costs at all (no fees, commission, spread or slippage anywhere in the PnL).
L5: Parameters are searched/optimized over the whole sample and the best in-sample result is reported as the performance, with no held-out or walk-forward evaluation.
```

The answer for each issue had `status` (present, absent, unclear), `evidence` and `confidence`.

## Second pass, system prompt

Sent once per repository with at least one "present", with the same code and the first-pass evidence.

```text
You are a skeptical reviewer checking another auditor's claims about trading backtest code.
For each claim, try hard to REFUTE it. Trace the actual data flow:
- Is the flagged line on the path that produces the performance the code reports (not dead code, not a plotting helper, not a label/target)?
- For future-data claims: is the forward-looking value actually used to choose a position that then earns that same future return?
- For same-bar claims: is the position applied to the return of the same bar that produced the signal, with no lag anywhere (including inside a library such as backtrader/vectorbt/backtesting.py, which by default execute on the next bar)?
- For no-cost claims: are fees/commission/slippage set anywhere, including library arguments (e.g. commission=, fees=, cerebro.broker.setcommission)?
- For optimization claims: is the best in-sample result reported with no held-out/walk-forward test?
Verdict per claim: "confirmed" only if the code clearly supports it; "rejected" if the code shows it is wrong; "unclear" otherwise.
Issue definitions:
L1: Future data in a signal or feature (e.g. shift(-k), iloc[i+1], centered windows, forward returns) used to decide a position. A forward-shifted series used ONLY as the prediction target/label, or to compute the PnL of a position decided earlier, is NOT L1.
L2: Same-bar execution: the position is taken on the same bar whose close produced the signal, with no lag (e.g. pos = sig then pos * returns of that same bar). Not L2 if the position is lagged (shift(1)) or returns are explicitly next-bar.
L3: Information from the test period leaks into training: scaler/normalizer/model/feature selection fit on the full dataset before a temporal split, or a shuffled/random train-test split on time series.
L4: Reported performance has no trading costs at all (no fees, commission, spread or slippage anywhere in the PnL).
L5: Parameters are searched/optimized over the whole sample and the best in-sample result is reported as the performance, with no held-out or walk-forward evaluation.
```
