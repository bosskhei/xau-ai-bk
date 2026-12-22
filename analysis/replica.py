"""Backtest a rule-based copy of the channel's current "SMC REAL" logic on 5-minute candles.

Rule decoded from 1,400 of their signals:
  - every hour, look at the last closed H1 candle
  - SELL if that candle fell more than $3.45 and the last 4h fell too, otherwise BUY
  - limit order $2 better than market, valid for 1 hour
  - SL $4, TP1 1.1R, TP2 1.9R

Variants test what drives the result:
  replica       the copy above
  fade          the opposite direction, same levels (is the direction the problem?)
  wide_atr      same direction, SL = 1x H1 ATR, TP 1.5R / 2.5R (is the tiny SL the problem?)
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.stdout.reconfigure(encoding="utf-8")
DATA = Path(__file__).resolve().parent.parent / "data"
SPREAD = 0.30

h1 = pd.read_pickle(DATA / "gc_1h.pkl")
m5 = pd.read_pickle(DATA / "gc_5m.pkl")
tr = pd.concat([h1.High - h1.Low, (h1.High - h1.Close.shift()).abs(),
                (h1.Low - h1.Close.shift()).abs()], axis=1).max(axis=1)
h1["atr"] = tr.ewm(alpha=1 / 14).mean()
h1["body"] = h1.Close - h1.Open
h1["ret4h"] = h1.Close - h1.Close.shift(4)


def replay(t, side, entry, sl, tp1, tp2, valid_h=1, hold_h=24):
    w = m5[(m5.index >= t) & (m5.index < t + pd.Timedelta(hours=valid_h + hold_h))]
    if len(w) < 12:
        return None
    H, L, idx = w.High.to_numpy(), w.Low.to_numpy(), w.index
    fill = None
    for k in range(len(w)):
        if idx[k] >= t + pd.Timedelta(hours=valid_h):
            break
        if (L[k] <= entry) if side == 1 else (H[k] >= entry):
            fill = k
            break
    if fill is None:
        return {"filled": False}
    hit1 = False
    for k in range(fill, len(w)):
        stop = (L[k] <= sl) if side == 1 else (H[k] >= sl)
        a1 = k > fill and ((H[k] >= tp1) if side == 1 else (L[k] <= tp1))
        a2 = k > fill and ((H[k] >= tp2) if side == 1 else (L[k] <= tp2))
        if stop:
            return {"filled": True, "tp1": hit1, "tp2": False}
        hit1 |= a1
        if a2:
            return {"filled": True, "tp1": True, "tp2": True}
    return None  # still open at the end of the data


def run(variant):
    rows = []
    hours = h1.index[(h1.index >= m5.index[0]) & (h1.index <= m5.index[-1] - pd.Timedelta(hours=2))]
    for i_t in hours:
        prev = h1.index[h1.index < i_t]
        if len(prev) < 20:
            continue
        p = h1.loc[prev[-1]]
        if i_t - prev[-1] > pd.Timedelta(hours=1):   # skip the first hour after a market break
            continue
        side = -1 if (p.body < -3.45 and p.ret4h < 0) else 1
        if variant == "fade":
            side = -side
        mkt = p.Close
        if variant == "wide_atr":
            entry, risk, r1, r2 = mkt - side * 2, p.atr, 1.5, 2.5
        else:
            entry, risk, r1, r2 = mkt - side * 2, 4.0, 1.1, 1.9
        res = replay(i_t, side, entry, entry - side * risk, entry + side * r1 * risk, entry + side * r2 * risk)
        if res is None:
            continue
        res.update(side=side, risk=risk, r1=r1, r2=r2)
        rows.append(res)
    d = pd.DataFrame(rows)
    f = d[d.filled].copy()
    for c in ["tp1", "tp2"]:
        f[c] = f[c].astype(bool)
    cost = SPREAD / f.risk
    f["r"] = np.where(f.tp1, 0.5 * f.r1 + 0.5 * np.where(f.tp2, f.r2, 0), -1) - cost
    return {"signals": len(d), "fill%": 100 * d.filled.mean(), "TP1%": 100 * f.tp1.mean(),
            "TP2%": 100 * f.tp2.mean(), "avgR": f.r.mean(), "sumR": f.r.sum(),
            "BUY%": 100 * (f.side == 1).mean()}


print(f"5m data {m5.index[0]:%Y-%m-%d} .. {m5.index[-1]:%Y-%m-%d}, spread ${SPREAD}, "
      "plan: half at TP1, SL to entry, half at TP2\n")
print(pd.DataFrame({v: run(v) for v in ["replica", "fade", "wide_atr"]}).T.round(2).to_string())
