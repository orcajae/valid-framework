import json, random
random.seed(11)
def strat(p1=False, p1_ok_idiom=False, v4=False, p2=False, p3=False, htf=True, kind="ema"):
    ver = "//@version=4" if v4 else "//@version=5"
    s_fn = "strategy" ; sec = "security" if v4 else "request.security"
    ta = "" if v4 else "ta."
    opts = []
    if not p3: opts += [f"commission_type=strategy.commission.percent", f"commission_value={random.choice([0.04,0.1,0.075])}", f"slippage={random.choice([1,2,3])}"]
    if p2: opts.append("process_orders_on_close=true")
    head = f'{ver}\n{s_fn}("{kind.upper()} trend {random.randint(1,99)}", overlay=true, initial_capital=10000, default_qty_type=strategy.percent_of_equity, default_qty_value=100{", " + ", ".join(opts) if opts else ""})\n'
    inp = "input" if v4 else "input.int"
    body = f'fastLen = {inp}({random.randint(5,20)}, "Fast")\nslowLen = {inp}({random.randint(30,100)}, "Slow")\n'
    if htf:
        if p1: src, la = "close", "barmerge.lookahead_on"
        elif p1_ok_idiom: src, la = "close[1]", "barmerge.lookahead_on"
        else: src, la = "close", "barmerge.lookahead_off"
        body += f'htfClose = {sec}(syminfo.tickerid, "{random.choice(["D","240","W"])}", {src}, lookahead={la})\nhtfEma = {sec}(syminfo.tickerid, "D", {ta}ema(close, 50){"[1]" if p1_ok_idiom else ""}, lookahead={la})\ntrendUp = htfClose > htfEma\n'
    else:
        body += "trendUp = true\n"
    if kind == "ema":
        body += f"fast = {ta}ema(close, fastLen)\nslow = {ta}ema(close, slowLen)\nlongCond = {ta}crossover(fast, slow) and trendUp\nexitCond = {ta}crossunder(fast, slow)\n"
    else:
        body += f"r = {ta}rsi(close, 14)\nlongCond = r < 30 and trendUp\nexitCond = r > 70\n"
    body += 'if longCond\n    strategy.entry("L", strategy.long)\nif exitCond\n    strategy.close("L")\n'
    return head + body
plan = []
for i in range(8): plan.append(dict(kind=random.choice(["ema","rsi"]), v4=i%3==0))            # clean
for i in range(4): plan.append(dict(kind="ema", p1_ok_idiom=True, v4=i%2==0))                  # clean tricky
for i in range(6): plan.append(dict(kind=random.choice(["ema","rsi"]), p1=True, v4=i%2==0))    # P1
for i in range(5): plan.append(dict(kind=random.choice(["ema","rsi"]), p3=True, htf=i%2==0))   # P3
for i in range(4): plan.append(dict(kind="rsi", p2=True))                                       # P2
plan.append(dict(kind="ema", p1=True, p3=True)); plan.append(dict(kind="rsi", p2=True, p3=True))
random.shuffle(plan); items = []
for n, p in enumerate(plan):
    fn = f"calib/p{n:02d}.pine"; open(fn, "w").write(strat(**p))
    items.append({"file": fn, "leaks": [k.upper() for k in ("p1","p2","p3") if p.get(k)], "tricky": p.get("p1_ok_idiom", False)})
json.dump(items, open("calib/labels.json", "w"), indent=1); print(len(items), "files")
