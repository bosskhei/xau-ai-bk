"""Try to recover the channel's decision rules from price features at signal time."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import cross_val_score
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor, export_text

sys.stdout.reconfigure(encoding="utf-8")
DATA = Path(__file__).resolve().parent.parent / "data"

h1 = pd.read_pickle(DATA / "gc_1h.pkl")
c = h1.Close
ema = lambda n: c.ewm(span=n, adjust=False).mean()
delta = c.diff()
rsi = 100 - 100 / (1 + delta.clip(lower=0).ewm(alpha=1 / 14).mean() / (-delta.clip(upper=0)).ewm(alpha=1 / 14).mean())
tr = pd.concat([h1.High - h1.Low, (h1.High - c.shift()).abs(), (h1.Low - c.shift()).abs()], axis=1).max(axis=1)
atr = tr.ewm(alpha=1 / 14).mean()
F = pd.DataFrame({
    "ret1h": c - c.shift(1), "ret4h": c - c.shift(4), "ret24h": c - c.shift(24),
    "vs_ema20": c - ema(20), "vs_ema50": c - ema(50), "vs_ema200": c - ema(200),
    "ema20_50": ema(20) - ema(50), "rsi": rsi, "atr": atr,
    "body1h": c - h1.Open, "pos24h": (c - h1.Low.rolling(24).min()) / (h1.High.rolling(24).max() - h1.Low.rolling(24).min()),
})
# a signal posted at hh:00 can only know candles that closed by hh:00
F.index = F.index + pd.Timedelta(hours=1)

sig = pd.read_csv(DATA / "telegram_history.tsv", sep="\t", dtype=str)
sig["t"] = pd.to_datetime(sig.time).dt.tz_localize("Asia/Jakarta").dt.tz_convert("UTC")
sig["prob"] = pd.to_numeric(sig.prob, errors="coerce")
X = F.reindex(sig.t, method="ffill", tolerance=pd.Timedelta(hours=2)).reset_index(drop=True)
d = pd.concat([sig[["fmt", "side", "prob", "strength", "zone"]], X], axis=1).dropna(subset=list(F.columns))
d["buy"] = (d.side == "BUY").astype(int)

for fmt, g in d.groupby("fmt"):
    if len(g) < 100:
        continue
    print(f"\n===== format {fmt} ({len(g)} signals): share of BUY when feature > 0 vs < 0")
    for col in ["ret1h", "ret4h", "ret24h", "vs_ema20", "vs_ema50", "vs_ema200", "ema20_50", "body1h"]:
        up, dn = g[g[col] > 0].buy.mean(), g[g[col] <= 0].buy.mean()
        print(f"  {col:<10} up: {up:5.0%}  down: {dn:5.0%}")
    print(f"  rsi>60 BUY {g[g.rsi > 60].buy.mean():.0%} | rsi<40 BUY {g[g.rsi < 40].buy.mean():.0%}")
    feats = list(F.columns)
    for depth in (2, 3):
        tree = DecisionTreeClassifier(max_depth=depth, min_samples_leaf=40, random_state=0)
        acc = cross_val_score(tree, g[feats], g.buy, cv=5).mean()
        print(f"  decision tree depth {depth}: cross-validated accuracy {acc:.1%} "
              f"(always-majority baseline {max(g.buy.mean(), 1 - g.buy.mean()):.1%})")
    tree = DecisionTreeClassifier(max_depth=3, min_samples_leaf=40, random_state=0).fit(g[feats], g.buy)
    print(export_text(tree, feature_names=feats, decimals=2))

s = d[d.fmt == "S"].dropna(subset=["prob"])
print("\n===== what drives the stated probability (SMC REAL)?")
print(s[["prob"] + list(F.columns)].corr()["prob"].drop("prob").round(2).sort_values().to_string())
reg = DecisionTreeRegressor(max_depth=3, min_samples_leaf=40, random_state=0)
print("tree R^2 (cv):", round(cross_val_score(reg, s[list(F.columns)], s.prob, cv=5, scoring="r2").mean(), 2))
print("\nprob by zone:", s.groupby("zone").prob.mean().round(1).to_dict())
