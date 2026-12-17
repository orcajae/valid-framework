"""Shared prompt, schema, pricing and ledger for the leak census."""
import csv, datetime, json
MODEL = "claude-opus-5-5"
PRICE = {"claude-opus-5-5": (4.0, 20.0)}  # $/MTok in/out; cache write 1.25x, read 0.05x; batch 0.5x
LEAKS = {
 "L1": "Future data in a signal or feature (e.g. shift(-k), iloc[i+1], centered windows, forward returns) used to decide a position. A forward-shifted series used ONLY as the prediction target/label, or to compute the PnL of a position decided earlier, is NOT L1.",
 "L2": "Same-bar execution: the position is taken on the same bar whose close produced the signal, with no lag (e.g. pos = sig then pos * returns of that same bar). Not L2 if the position is lagged (shift(1)) or returns are explicitly next-bar.",
 "L3": "Information from the test period leaks into training: scaler/normalizer/model/feature selection fit on the full dataset before a temporal split, or a shuffled/random train-test split on time series.",
 "L4": "Reported performance has no trading costs at all (no fees, commission, spread or slippage anywhere in the PnL).",
 "L5": "Parameters are searched/optimized over the whole sample and the best in-sample result is reported as the performance, with no held-out or walk-forward evaluation.",
}
VALID_MAP = {"L1": "V3", "L2": "V3", "L3": "V3", "L4": "V7", "L5": "V4/V5"}
SYSTEM = """You audit trading backtest code for specific, checkable leakage and cost errors.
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
""" + "\n".join(f"{k}: {v}" for k, v in LEAKS.items())
ISSUE = {"type": "object", "additionalProperties": False,
         "required": ["status", "evidence", "confidence"],
         "properties": {"status": {"type": "string", "enum": ["present", "absent", "unclear"]},
                        "evidence": {"type": "string"},
                        "confidence": {"type": "string", "enum": ["high", "medium", "low"]}}}
SCHEMA = {"type": "object", "additionalProperties": False,
          "required": ["is_backtest", "L1", "L2", "L3", "L4", "L5"],
          "properties": {"is_backtest": {"type": "boolean"}, **{k: ISSUE for k in LEAKS}}}

def numbered(code):
    return "\n".join(f"{i+1:4d}| {l}" for i, l in enumerate(code.splitlines()))

def params(user_text, effort="high"):
    return dict(model=MODEL, max_tokens=8000,
                system=[{"type": "text", "text": SYSTEM, "cache_control": {"type": "ephemeral", "ttl": "1h"}}],
                output_config={"effort": effort, "format": {"type": "json_schema", "schema": SCHEMA}},
                messages=[{"role": "user", "content": user_text}])

def cost(u, model=MODEL, batch=False):
    pi, po = PRICE[model]
    cw = getattr(u, "cache_creation_input_tokens", 0) or 0
    cr = getattr(u, "cache_read_input_tokens", 0) or 0
    usd = (u.input_tokens * pi + cw * pi * 2.0 + cr * pi * 0.05 + u.output_tokens * po) / 1e6  # 1h cache write = 2x
    return usd * (0.5 if batch else 1.0)

def ledger(job, u, mode="sync", batch=False):
    usd = cost(u, batch=batch)
    with open("ledger.csv", "a", newline="") as f:
        csv.writer(f).writerow([datetime.datetime.utcnow().isoformat(timespec="seconds") + "Z", job, MODEL, mode,
                                u.input_tokens, getattr(u, "cache_creation_input_tokens", 0) or 0,
                                getattr(u, "cache_read_input_tokens", 0) or 0, u.output_tokens, f"{usd:.5f}"])
    return usd
