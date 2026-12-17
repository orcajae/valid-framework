"""Step 1 (free): list public Python repos with trading backtests via GitHub search API. Metadata only."""
import json, subprocess, time
QUERIES = [
    "backtest strategy language:python pushed:>2025-01-01",
    "trading bot backtest language:python pushed:>2025-01-01",
    "backtrader strategy language:python pushed:>2025-01-01",
    "vectorbt strategy language:python pushed:>2025-01-01",
    "backtesting.py strategy language:python pushed:>2025-01-01",
    "crypto trading strategy backtest language:python pushed:>2025-01-01",
    "algorithmic trading backtest language:python pushed:>2025-01-01",
]
seen = {}
for q in QUERIES:
    for page in range(1, 11):  # API cap: 1000 results/query
        r = subprocess.run(["gh", "api", "-X", "GET", "search/repositories", "-f", f"q={q}",
                            "-f", "per_page=100", "-f", f"page={page}", "-f", "sort=updated"],
                           capture_output=True, text=True)
        if r.returncode != 0:
            print("stop", q, page, r.stderr[:120]); break
        items = json.loads(r.stdout).get("items", [])
        for it in items:
            seen.setdefault(it["full_name"], {k: it[k] for k in
                ("full_name", "stargazers_count", "size", "pushed_at", "fork", "default_branch", "description")})
        if len(items) < 100: break
        time.sleep(2.5)  # search API: 30 req/min
    print(q, "→ total", len(seen))
json.dump(list(seen.values()), open("data/repos_raw.json", "w"), indent=1)
