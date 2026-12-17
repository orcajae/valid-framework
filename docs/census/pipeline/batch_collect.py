"""Collect batch results → data/results_main.json, add cost to ledger, apply pre-registered rule
(present without evidence → unclear), print headline stats with denominators."""
import json, collections, anthropic
from audit_core import LEAKS, ledger
c = anthropic.Anthropic(); meta = json.load(open("data/batch_main.json"))
res, total, bad = {}, 0.0, collections.Counter()
for r in c.messages.batches.results(meta["batch_id"]):
    repo = meta["idmap"][r.custom_id]
    if r.result.type != "succeeded": bad[r.result.type] += 1; continue
    m = r.result.message; total += ledger("batch_main", m.usage, mode="batch", batch=True)
    if m.stop_reason != "end_turn": bad[m.stop_reason] += 1; continue
    p = json.loads(next(b.text for b in m.content if b.type == "text"))
    for L in LEAKS:
        if p[L]["status"] == "present" and len(p[L]["evidence"].strip()) < 5:
            p[L]["status"] = "unclear"; p[L]["downgraded"] = True
    res[repo] = p
json.dump(res, open("data/results_main.json", "w"), indent=1)
bt = {k: v for k, v in res.items() if v["is_backtest"]}
print(f"parsed={len(res)} failed={dict(bad)} backtest={len(bt)} cost=${total:.2f}")
for L in LEAKS:
    cnt = collections.Counter(v[L]["status"] for v in bt.values())
    print(L, dict(cnt), f"present={cnt['present']}/{len(bt)} ({cnt['present']/len(bt):.1%})")
anyp = sum(1 for v in bt.values() if any(v[L]["status"] == "present" for L in LEAKS))
leak3 = sum(1 for v in bt.values() if any(v[L]["status"] == "present" for L in ("L1", "L2", "L3")))
print(f"any L1-L5 present: {anyp}/{len(bt)} ({anyp/len(bt):.1%}) | future-info leak L1-L3: {leak3}/{len(bt)} ({leak3/len(bt):.1%})")
