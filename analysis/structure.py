"""Describe how the copied signals are built: distances, probability tiers, zones, timing."""
import sys

import pandas as pd

sys.stdout.reconfigure(encoding="utf-8")
d = pd.read_csv(sys.argv[1], sep="\t", dtype=str)
for c in ["prob", "entry", "market", "sl", "tp1", "tp2"]:
    d[c] = pd.to_numeric(d[c], errors="coerce")
d["sgn"] = d.side.map({"BUY": 1, "SELL": -1})
d["sl_d"] = ((d.entry - d.sl) * d.sgn).round(2)
d["tp1_d"] = ((d.tp1 - d.entry) * d.sgn).round(2)
d["tp2_d"] = ((d.tp2 - d.entry) * d.sgn).round(2)
d["lim_d"] = ((d.market - d.entry) * d.sgn).round(2)  # >0: limit is a pullback from market
d["t"] = pd.to_datetime(d.time)

for f, g in d.groupby("fmt"):
    print(f"\n===== format {f}: {len(g)} signals, {g.t.min():%Y-%m-%d} .. {g.t.max():%Y-%m-%d}")
    print("side:", g.side.value_counts().to_dict(), "| order type:", g.otype.value_counts().to_dict())
    print("SL/TP1/TP2 distance combos (top):")
    print(g.groupby(["sl_d", "tp1_d", "tp2_d"]).size().sort_values(ascending=False).head(8).to_string())
    mins = g.t.dt.minute.value_counts().head(4).to_dict()
    gaps = g.t.sort_values().diff().dt.total_seconds().div(60).value_counts().head(4).to_dict()
    print("minute of post:", mins, "| minutes between signals:", gaps)
    flips = (g.sort_values("t").side != g.sort_values("t").side.shift()).mean()
    print(f"side changes vs previous signal: {flips:.0%}")
    if f == "S":
        print("\nprob x strength:")
        print(pd.crosstab(g.prob, g.strength).to_string())
        print("\nprob -> (SL,TP1,TP2):")
        print(g.groupby(["prob", "sl_d", "tp1_d", "tp2_d"]).size().to_string())
        print("\nzone x order type:")
        print(pd.crosstab(g.zone, g.otype).to_string())
        print("\nzone x side:")
        print(pd.crosstab(g.zone, g.side).to_string())
        print("\nlimit distance from market (USD, + = pullback):")
        print(g[g.otype == "L"].lim_d.describe().round(2).to_string())
        print((g[g.otype == "L"].lim_d < 0).sum(), "limits placed on the wrong side of market")
        print("\nprob by side:")
        print(g.groupby("side").prob.describe().round(1).to_string())
    if f in ("O", "K"):
        print("\nreasons (top):")
        print(g.reason.value_counts().head(6).to_string())
