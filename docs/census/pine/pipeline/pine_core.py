"""Pine Script (TradingView) leak audit: prompt + schema. Reuses ledger/cost from audit_core."""
from audit_core import MODEL, numbered, ledger
LEAKS = {
 "P1": "Future data in the backtest: request.security()/security() called with lookahead=barmerge.lookahead_on (or lookahead=true) on a series WITHOUT a [1] (or larger) history offset, so historical bars read a higher-timeframe value before that bar closed; or any other construct that lets past bars use later data in the strategy's entry/exit logic. NOT P1: lookahead_on with expression[1] (the standard non-repainting idiom), lookahead_off (default), same-timeframe security calls, values used only in plots/labels.",
 "P2": "Fills at the signal bar's close: strategy(... process_orders_on_close=true ...) so orders execute on the same bar close that produced the signal.",
 "P3": "No trading costs: the strategy() declaration (and strategy.* calls) set neither a commission (commission_value / commission_type) nor slippage, so TradingView's default of zero cost applies.",
}
SYSTEM = """You audit TradingView Pine Script strategies for specific, checkable issues that inflate backtest results.
For each issue P1-P3 decide "present", "absent" or "unclear", quoting exact line(s) with line numbers as evidence for "present".
Rules:
- Judge only the code given. Prefer "unclear" over "present" when evidence is not in the code.
- If the script is an indicator/study with no strategy() backtest, set is_strategy=false and mark all issues "absent".
Issues:
""" + "\n".join(f"{k}: {v}" for k, v in LEAKS.items())
ISSUE = {"type": "object", "additionalProperties": False, "required": ["status", "evidence", "confidence"],
         "properties": {"status": {"type": "string", "enum": ["present", "absent", "unclear"]}, "evidence": {"type": "string"},
                        "confidence": {"type": "string", "enum": ["high", "medium", "low"]}}}
SCHEMA = {"type": "object", "additionalProperties": False, "required": ["is_strategy", *LEAKS],
          "properties": {"is_strategy": {"type": "boolean"}, **{k: ISSUE for k in LEAKS}}}
def params(user_text, effort="high"):
    return dict(model=MODEL, max_tokens=6000,
                system=[{"type": "text", "text": SYSTEM, "cache_control": {"type": "ephemeral", "ttl": "1h"}}],
                output_config={"effort": effort, "format": {"type": "json_schema", "schema": SCHEMA}},
                messages=[{"role": "user", "content": user_text}])
