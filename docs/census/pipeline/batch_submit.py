"""Submit one Message Batch (Opus 5.5, 50% off) for all packed repos. Saves id map + batch id."""
import json, glob, os, sys, anthropic
from anthropic.types.message_create_params import MessageCreateParamsNonStreaming
from anthropic.types.messages.batch_create_params import Request
from audit_core import params
client = anthropic.Anthropic()
packs = sorted(glob.glob("packs/*.txt"))
stats = {n: c for n, c, _ in json.load(open("data/pack_stats.json"))}
idmap, reqs = {}, []
for i, p in enumerate(packs):
    name = os.path.basename(p)[:-4]
    if stats.get(name, 0) == 0: continue
    cid = f"r{i:04d}"; idmap[cid] = name.replace("__", "/", 1)
    reqs.append(Request(custom_id=cid, params=MessageCreateParamsNonStreaming(**params(open(p).read()))))
if "--dry" in sys.argv: print(len(reqs), "requests ready"); sys.exit()
b = client.messages.batches.create(requests=reqs)
json.dump({"batch_id": b.id, "idmap": idmap}, open("data/batch_main.json", "w"), indent=1)
print("submitted", b.id, len(reqs))
