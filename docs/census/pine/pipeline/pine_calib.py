import json, concurrent.futures as cf, anthropic
from pine_core import *
c = anthropic.Anthropic(); items = json.load(open("pine/calib/labels.json"))
def one(it):
    r = c.messages.create(**params("File: strategy.pine\n\n" + numbered(open("pine/" + it["file"]).read())))
    usd = ledger("pine_calib", r.usage)
    return it, json.loads(next(b.text for b in r.content if b.type == "text")), usd
tp = fp = fn = tn = 0; tot = 0; out = []
with cf.ThreadPoolExecutor(6) as ex:
    for it, p, usd in ex.map(one, items):
        tot += usd; out.append({**it, "pred": p})
        for L in LEAKS:
            st = p[L]["status"]; st = "unclear" if st == "present" and len(p[L]["evidence"].strip()) < 5 else st
            t = L in it["leaks"]
            if st == "present" and t: tp += 1
            elif st == "present": fp += 1; print("FP", it["file"], L, "tricky" if it["tricky"] else "", p[L]["evidence"][:120])
            elif t: fn += 1; print("FN", it["file"], L, st)
            else: tn += 1
json.dump(out, open("pine/calib/results.json", "w"), indent=1)
print(f"TP={tp} FP={fp} FN={fn} TN={tn} precision={tp/max(1,tp+fp):.1%} recall={tp/max(1,tp+fn):.1%} cost=${tot:.3f}")
