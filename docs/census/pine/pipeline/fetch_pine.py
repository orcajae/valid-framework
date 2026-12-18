import json, random, subprocess, base64, os, collections, concurrent.futures as cf
random.seed(20261218)
d = json.load(open("pine_files.json"))
by = collections.defaultdict(list)
for x in d: by[x["repo"]].append(x["path"])
pick = [(r, p) for r, ps in sorted(by.items()) for p in random.sample(sorted(ps), min(3, len(ps)))]
os.makedirs("src", exist_ok=True)
def get(rp):
    r, p = rp; fn = "src/" + (r + "__" + p).replace("/", "__")
    if os.path.exists(fn): return fn
    o = subprocess.run(["gh", "api", f"repos/{r}/contents/{p}", "--jq", ".content"], capture_output=True, text=True)
    if o.returncode: return None
    try: open(fn, "w").write(base64.b64decode(o.stdout).decode("utf-8", "ignore")); return fn
    except Exception: return None
with cf.ThreadPoolExecutor(8) as ex: got = list(ex.map(get, pick))
meta = [{"repo": r, "path": p, "file": f} for (r, p), f in zip(pick, got) if f]
json.dump(meta, open("pine_sample.json", "w"), indent=1)
sizes = sorted(os.path.getsize(m["file"]) for m in meta)
print("picked", len(pick), "downloaded", len(meta), "median bytes", sizes[len(sizes)//2], "p95", sizes[int(len(sizes)*.95)])
