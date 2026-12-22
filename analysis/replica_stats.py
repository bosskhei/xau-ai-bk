"""Measure the copied "SIGNAL AI TRADING SYSTEM" rule on 1-minute XAUUSD and save the
numbers the bot shows as its probability.

Rule (decoded from the group's 1,400 "XAU AI SMC REAL" signals):
  each hour, from the last closed H1 candle:
    SELL if the candle fell more than $3.45 and price is lower than 4 hours ago, else BUY
  limit $2 better than market, valid 1 hour; SL $4; TP1 1.1R ($4.40); TP2 1.9R ($7.60)
  plan: half closed at TP1, stop moved to entry, the rest at TP2; max 24 h; $0.30 spread
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.stdout.reconfigure(encoding="utf-8")
DATA = Path(__file__).resolve().parent.parent / "data"
LIMIT_OFF, SL, TP1, TP2, SPREAD = 2.0, 4.0, 4.4, 7.6, 0.30

m1 = pd.read_pickle(DATA / "xau_m1.pkl")
h1 = pd.read_pickle(DATA / "xau_h1.pkl")
T = m1.index.asi8
H, L = m1.High.to_numpy(np.float64), m1.Low.to_numpy(np.float64)
body = (h1.Close - h1.Open).to_numpy()
ret4 = (h1.Close - h1.Close.shift(4)).to_numpy()
close = h1.Close.to_numpy()
starts = (h1.index + pd.Timedelta(hours=1)).asi8
hour_ns, day_ns = 3600 * 10**9, 24 * 3600 * 10**9

rows = []
for i in range(4, len(h1)):
    j0 = np.searchsorted(T, starts[i])
    if j0 >= len(T) or T[j0] - starts[i] > 5 * 60 * 10**9:
        continue
    side = -1 if (body[i] < -3.45 and ret4[i] < 0) else 1
    e = close[i] - side * LIMIT_OFF
    jf_end = np.searchsorted(T, starts[i] + hour_ns)
    hit = (L[j0:jf_end] <= e) if side == 1 else (H[j0:jf_end] >= e)
    if not hit.any():
        rows.append((h1.index[i], side, False, False, False, np.nan))
        continue
    f = j0 + int(np.argmax(hit))
    j1 = np.searchsorted(T, T[f] + day_ns)
    hi, lo = H[f:j1] - e, L[f:j1] - e
    adverse = -np.minimum.accumulate(lo) if side == 1 else np.maximum.accumulate(hi)
    favour = np.maximum.accumulate(hi) if side == 1 else -np.minimum.accumulate(lo)
    favour[0] = 0  # inside the fill minute we can't tell if the target came after the fill
    m = j1 - f
    k_sl, k1, k2 = np.searchsorted(adverse, SL), np.searchsorted(favour, TP1), np.searchsorted(favour, TP2)
    tp1 = k1 < m and k1 < k_sl
    if tp1:
        # after TP1 the stop sits at entry: track price only from the next minute on
        rest = lo[k1 + 1:] if side == 1 else hi[k1 + 1:]
        if len(rest):
            back = -np.minimum.accumulate(rest) if side == 1 else np.maximum.accumulate(rest)
            k_be = k1 + 1 + np.searchsorted(back, 0.0)
        else:
            k_be = m
        tp2 = k2 < m and k2 < k_be
        r = 0.5 * TP1 / SL + (0.5 * TP2 / SL if tp2 else 0)
    else:
        tp2, r = False, (-1.0 if k_sl < m else 0.0)
    rows.append((h1.index[i], side, True, tp1, tp2, r - SPREAD / SL))

d = pd.DataFrame(rows, columns=["t", "side", "filled", "tp1", "tp2", "r"])


def stats(g):
    f = g[g.filled]
    return {"signals": len(g), "trades": int(len(f)), "fill_pct": round(100 * g.filled.mean(), 1),
            "tp1_pct": round(100 * f.tp1.mean(), 1), "tp2_pct": round(100 * f.tp2.mean(), 1),
            "avg_r": round(f.r.mean(), 3), "pf": round(f.r[f.r > 0].sum() / -f.r[f.r < 0].sum(), 2)}


end = d.t.max()
out = {"rule": __doc__.strip().splitlines()[3:7], "data_until": f"{end:%Y-%m-%d}"}
for label, since in [("last_12m", end - pd.DateOffset(months=12)), ("all_since_2019", d.t.min())]:
    g = d[d.t >= since]
    out[label] = {"BUY": stats(g[g.side == 1]), "SELL": stats(g[g.side == -1]), "ALL": stats(g)}
(DATA / "replica_stats.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
print(json.dumps({k: v for k, v in out.items() if k != "rule"}, indent=1))
print("\nper year (avg R):", d[d.filled].groupby(d.t.dt.year).r.mean().round(3).to_dict())
