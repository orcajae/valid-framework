"""Pass 2: independent skeptical verifier on every 'present' finding (one request per repo)."""
import json, os, anthropic
from anthropic.types.message_create_params import MessageCreateParamsNonStreaming
from anthropic.types.messages.batch_create_params import Request
from audit_core import LEAKS, MODEL
VSYS = """You are a skeptical reviewer checking another auditor's claims about trading backtest code.
For each claim, try hard to REFUTE it. Trace the actual data flow:
- Is the flagged line on the path that produces the performance the code reports (not dead code, not a plotting helper, not a label/target)?
- For future-data claims: is the forward-looking value actually used to choose a position that then earns that same future return?
- For same-bar claims: is the position applied to the return of the same bar that produced the signal, with no lag anywhere (including inside a library such as backtrader/vectorbt/backtesting.py, which by default execute on the next bar)?
- For no-cost claims: are fees/commission/slippage set anywhere, including library arguments (e.g. commission=, fees=, cerebro.broker.setcommission)?
- For optimization claims: is the best in-sample result reported with no held-out/walk-forward test?
Verdict per claim: "confirmed" only if the code clearly supports it; "rejected" if the code shows it is wrong; "unclear" otherwise.
Issue definitions:
""" + "\n".join(f"{k}: {v}" for k, v in LEAKS.items())
V = {"type": "object", "additionalProperties": False, "required": ["verdict", "reason"],
     "properties": {"verdict": {"type": "string", "enum": ["confirmed", "rejected", "unclear"]}, "reason": {"type": "string"}}}
res = json.load(open("data/results_main.json")); meta = json.load(open("data/batch_main.json"))
rev = {v: k for k, v in meta["idmap"].items()}
reqs, vmap = [], {}
for repo, p in res.items():
    if not p["is_backtest"]: continue
    claims = [L for L in LEAKS if p[L]["status"] == "present"]
    if not claims: continue
    code = open(f"packs/{repo.replace('/', '__', 1)}.txt").read()
    ctext = "\n".join(f"{L}: evidence = {p[L]['evidence']}" for L in claims)
    schema = {"type": "object", "additionalProperties": False, "required": claims, "properties": {L: V for L in claims}}
    cid = "v" + rev[repo][1:]; vmap[cid] = repo
    reqs.append(Request(custom_id=cid, params=MessageCreateParamsNonStreaming(
        model=MODEL, max_tokens=8000,
        system=[{"type": "text", "text": VSYS, "cache_control": {"type": "ephemeral", "ttl": "1h"}}],
        output_config={"effort": "high", "format": {"type": "json_schema", "schema": schema}},
        messages=[{"role": "user", "content": f"{code}\n\n---\nClaims to verify:\n{ctext}"}])))
b = anthropic.Anthropic().messages.batches.create(requests=reqs)
json.dump({"batch_id": b.id, "idmap": vmap}, open("data/batch_verify.json", "w"), indent=1)
print("submitted", b.id, len(reqs))
