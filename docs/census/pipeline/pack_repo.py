"""Pack the most backtest-relevant code of each repo into one numbered text (cap ~70k chars ≈ 18k tokens)."""
import json, os, re, sys, glob
CAP = 70_000
SKIP = re.compile(r"(^|/)(\.git|venv|\.venv|env|site-packages|node_modules|build|dist|__pycache__|tests?|docs?|examples?/data)(/|$)", re.I)
KW = re.compile(r"backtest|sharpe|pct_change|returns?\b|signal|position|strategy|train_test_split|\.fit\(|shift\(|commission|fee|slippage|drawdown|equity", re.I)
def nb_code(path):
    try:
        nb = json.load(open(path, errors="ignore"))
        return "\n".join("".join(c.get("source", "")) for c in nb.get("cells", []) if c.get("cell_type") == "code")
    except Exception: return ""
def pack(repo_dir):
    files = []
    for p in glob.glob(f"{repo_dir}/**/*", recursive=True):
        rel = os.path.relpath(p, repo_dir)
        if SKIP.search(rel) or not os.path.isfile(p): continue
        if p.endswith(".py"):
            try: code = open(p, errors="ignore").read()
            except Exception: continue
        elif p.endswith(".ipynb"): code = nb_code(p)
        else: continue
        if not code.strip() or len(code) > 200_000: continue
        score = len(KW.findall(code)) + (20 if re.search(r"backtest|strategy", rel, re.I) else 0)
        files.append((score, rel, code))
    files.sort(key=lambda x: -x[0])
    tree = "\n".join(sorted(r for _, r, _ in files))[:4000]
    out, used, shown = [], 0, []
    for score, rel, code in files:
        if score == 0: break
        lines = code.splitlines()
        block = f"\n===== File: {rel} =====\n" + "\n".join(f"{i+1:4d}| {l}" for i, l in enumerate(lines))
        if used + len(block) > CAP:
            if not out:  # first file too big: truncate with notice
                block = block[:CAP] + "\n[... file truncated ...]"
            else: continue
        out.append(block); used += len(block); shown.append(rel)
    header = f"Repository code files (Python/notebooks):\n{tree}\n\nFiles shown below ({len(shown)}): {', '.join(shown)}\nFiles not shown may exist; mark issues 'unclear' if they depend on unseen files.\n"
    return header + "".join(out), len(shown), used
if __name__ == "__main__":
    os.makedirs("packs", exist_ok=True)
    stats = []
    for d in sorted(glob.glob("repos/*")):
        name = os.path.basename(d)
        txt, n, used = pack(d)
        open(f"packs/{name}.txt", "w").write(txt)
        stats.append((name, n, used))
    json.dump(stats, open("data/pack_stats.json", "w"))
    import statistics as s
    print("repos", len(stats), "no-code", sum(1 for x in stats if x[1] == 0), "median chars", s.median(x[2] for x in stats), "total chars", sum(x[2] for x in stats))
