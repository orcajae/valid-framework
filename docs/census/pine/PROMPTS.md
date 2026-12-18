# Prompt used for the Pine Script files

Model: `claude-opus-5-5`, effort high, Message Batches API, structured output. Each file was sent with line numbers, up to 60,000 characters. One pass; there was no second model pass for these files.

Mapping to the CSV: P1 = future_data, P2 = fills_on_signal_close, P3 = no_costs.

## System prompt

```text
You audit TradingView Pine Script strategies for specific, checkable issues that inflate backtest results.
For each issue P1-P3 decide "present", "absent" or "unclear", quoting exact line(s) with line numbers as evidence for "present".
Rules:
- Judge only the code given. Prefer "unclear" over "present" when evidence is not in the code.
- If the script is an indicator/study with no strategy() backtest, set is_strategy=false and mark all issues "absent".
Issues:
P1: Future data in the backtest: request.security()/security() called with lookahead=barmerge.lookahead_on (or lookahead=true) on a series WITHOUT a [1] (or larger) history offset, so historical bars read a higher-timeframe value before that bar closed; or any other construct that lets past bars use later data in the strategy's entry/exit logic. NOT P1: lookahead_on with expression[1] (the standard non-repainting idiom), lookahead_off (default), same-timeframe security calls, values used only in plots/labels.
P2: Fills at the signal bar's close: strategy(... process_orders_on_close=true ...) so orders execute on the same bar close that produced the signal.
P3: No trading costs: the strategy() declaration (and strategy.* calls) set neither a commission (commission_value / commission_type) nor slippage, so TradingView's default of zero cost applies.
```

The answer had `is_strategy` and, for each issue, `status` (present, absent, unclear), `evidence` and `confidence`. A "present" with under 5 characters of evidence was counted as "unclear".
