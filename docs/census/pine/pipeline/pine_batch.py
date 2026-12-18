import json, sys, time, collections, anthropic
from anthropic.types.message_create_params import MessageCreateParamsNonStreaming
from anthropic.types.messages.batch_create_params import Request
from pine_core import *
c = anthropic.Anthropic()
if sys.argv[1] == "submit":
    meta = json.load(open("pine/pine_sample.json")); idmap = {}; reqs = []
    for i, m in enumerate(meta):
        code = open("pine/" + m["file"], errors="ignore").read()[:60000]
        cid = f"p{i:04d}"; idmap[cid] = m
        reqs.append(Request(custom_id=cid, params=MessageCreateParamsNonStreaming(**params(f"File: {m['path'].split('/')[-1]}\n\n{numbered(code)}"))))
    b = c.messages.batches.create(requests=reqs)
    json.dump({"batch_id": b.id, "idmap": idmap}, open("pine/batch.json", "w")); print("submitted", b.id, len(reqs))
elif sys.argv[1] == "wait":
    bid = json.load(open("pine/batch.json"))["batch_id"]
    while c.messages.batches.retrieve(bid).processing_status != "ended": time.sleep(90)
    print("ended")
elif sys.argv[1] == "collect":
    meta = json.load(open("pine/batch.json")); res = {}; tot = 0; bad = collections.Counter()
    for r in c.messages.batches.results(meta["batch_id"]):
        if r.result.type != "succeeded": bad[r.result.type] += 1; continue
        m = r.result.message; tot += ledger("pine_batch", m.usage, mode="batch", batch=True)
        if m.stop_reason != "end_turn": bad[m.stop_reason] += 1; continue
        p = json.loads(next(b.text for b in m.content if b.type == "text"))
        for L in LEAKS:
            if p[L]["status"] == "present" and len(p[L]["evidence"].strip()) < 5: p[L]["status"] = "unclear"
        res[r.custom_id] = {**meta["idmap"][r.custom_id], **p}
    json.dump(res, open("pine/results.json", "w"), indent=1)
    st = [v for v in res.values() if v["is_strategy"]]; N = len(st)
    print(f"parsed={len(res)} failed={dict(bad)} strategies={N} repos={len({v['repo'] for v in st})} cost=${tot:.2f}")
    for L in LEAKS:
        k = sum(1 for v in st if v[L]["status"] == "present"); print(L, f"{k}/{N} = {k/N:.1%}", dict(collections.Counter(v[L]['status'] for v in st)))
