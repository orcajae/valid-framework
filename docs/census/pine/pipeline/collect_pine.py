"""Collect public .pine strategy files via GitHub code search (metadata only), then download raw files."""
import json, subprocess, time, os, base64, collections
QS = ["strategy.entry extension:pine", "strategy.entry request.security extension:pine", "strategy.entry ta.crossover extension:pine",
      "strategy.entry strategy.exit extension:pine", "strategy.entry commission_value extension:pine", "strategy.entry security extension:pine",
      "strategy.entry ta.rsi extension:pine", "strategy.entry input.int extension:pine", "strategy.close extension:pine"]
files = {}
for q in QS:
    for page in range(1, 11):
        r = subprocess.run(["gh", "api", "-X", "GET", "search/code", "-f", f"q={q}", "-f", "per_page=100", "-f", f"page={page}"], capture_output=True, text=True)
        if r.returncode:
            if "rate limit" in r.stderr.lower(): time.sleep(65); continue
            print("stop", q, page, r.stderr[:100]); break
        items = json.loads(r.stdout).get("items", [])
        for it in items:
            files[(it["repository"]["full_name"], it["path"])] = it["repository"]["fork"]
        time.sleep(7)
        if len(items) < 100: break
    print(q, "→ files", len(files), "repos", len({k[0] for k in files}), flush=True)
json.dump([{"repo": r, "path": p, "fork": f} for (r, p), f in files.items()], open("pine_files.json", "w"), indent=1)
