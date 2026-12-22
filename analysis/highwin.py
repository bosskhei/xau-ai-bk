"""Search for a high win-rate XAUUSD setup that still makes money, without fooling ourselves.

Two mean-reversion ideas (they naturally win often: buy a dip inside an uptrend,
take a modest profit, give it room):
  rsi2   H4 uptrend + H1 above EMA200, RSI(2) < 10  -> buy   (mirror for sells)
  bband  H4 uptrend, H1 closes below lower Bollinger band(20, 2) -> buy  (mirror)

Each is tried with a small fixed grid of TP/SL sizes in ATR units. The best
combination is chosen ONLY on the training period (win rate >= 65% and the best
average R), and then judged on the later test period it never saw.

Rules of the replay: entry at the close of the signal candle, one trade at a time
per setup, stop checked before target inside a candle (conservative), exit at
market after 24 hours, $0.30 spread charged on every trade.
"""
import itertools
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.stdout.reconfigure(encoding="utf-8")
DATA = Path(__file__).resolve().parent.parent / "data"
SPREAD = 0.30
SPLIT = pd.Timestamp("2026-04-01", tz="UTC")
MAX_HOLD = 24

h = pd.read_pickle(DATA / "gc_1h.pkl").copy()
c = h.Close
ema = lambda s, n: s.ewm(span=n, adjust=False).mean()
tr = pd.concat([h.High - h.Low, (h.High - c.shift()).abs(), (h.Low - c.shift()).abs()], axis=1).max(axis=1)
h["atr"] = tr.ewm(alpha=1 / 14, adjust=False).mean()
d = c.diff()
h["rsi2"] = 100 - 100 / (1 + d.clip(lower=0).ewm(alpha=1 / 2, adjust=False).mean()
                         / (-d.clip(upper=0)).ewm(alpha=1 / 2, adjust=False).mean().replace(0, 1e-9))
h["ema200"] = ema(c, 200)
sma20, sd20 = c.rolling(20).mean(), c.rolling(20).std()
h["bb_lo"], h["bb_hi"] = sma20 - 2 * sd20, sma20 + 2 * sd20
h4 = c.resample("4h").last().dropna()
h["h4"] = np.sign(ema(h4, 50) - ema(h4, 200)).shift(1).reindex(h.index, method="ffill")
h = h.iloc[300:]

O, H, L, C = (h[k].to_numpy() for k in ["Open", "High", "Low", "Close"])
ATR, RSI, E200, BLO, BHI, T4 = (h[k].to_numpy() for k in ["atr", "rsi2", "ema200", "bb_lo", "bb_hi", "h4"])
IDX = h.index


def side_at(i, setup):
    if setup == "rsi2":
        if T4[i] > 0 and C[i] > E200[i] and RSI[i] < 10:
            return 1
        if T4[i] < 0 and C[i] < E200[i] and RSI[i] > 90:
            return -1
    else:
        if T4[i] > 0 and C[i] < BLO[i]:
            return 1
        if T4[i] < 0 and C[i] > BHI[i]:
            return -1
    return 0


def backtest(setup, tp_atr, sl_atr):
    trades, i, n = [], 0, len(C)
    while i < n - 1:
        s = side_at(i, setup)
        if s == 0 or not np.isfinite(ATR[i]):
            i += 1
            continue
        e, risk = C[i], sl_atr * ATR[i]
        sl, tp = e - s * risk, e + s * tp_atr * ATR[i]
        exit_px, j = None, i + 1
        while j < min(i + 1 + MAX_HOLD, n):
            if (L[j] <= sl) if s == 1 else (H[j] >= sl):
                exit_px = sl
                break
            if (H[j] >= tp) if s == 1 else (L[j] <= tp):
                exit_px = tp
                break
            j += 1
        if exit_px is None:
            if j >= n:
                break
            j = min(j, n - 1)
            exit_px = C[j]
        r = ((exit_px - e) * s - SPREAD) / risk
        trades.append((IDX[i], s, r, exit_px == tp))
        i = j + 1
    return pd.DataFrame(trades, columns=["t", "side", "r", "win_tp"])


def summary(t):
    if len(t) == 0:
        return {"trades": 0}
    eq = t.r.cumsum()
    losses = (t.r < 0).astype(int)
    streak = losses.groupby((losses != losses.shift()).cumsum()).cumsum().max()
    months = max((t.t.iloc[-1] - t.t.iloc[0]).days / 30.4, 1)
    return {"trades": len(t), "per_month": len(t) / months, "win%": 100 * (t.r > 0).mean(),
            "avgR": t.r.mean(), "totalR": t.r.sum(), "maxDD_R": (eq.cummax() - eq).max(),
            "worst_streak": int(streak), "pf": t.r[t.r > 0].sum() / -t.r[t.r < 0].sum()}


grid = list(itertools.product(["rsi2", "bband"], [0.5, 0.75, 1.0], [1.0, 1.5, 2.0]))
rows = []
for setup, tp, sl in grid:
    t = backtest(setup, tp, sl)
    tr_, te = t[t.t < SPLIT], t[t.t >= SPLIT]
    a, b = summary(tr_), summary(te)
    rows.append({"setup": setup, "tp_atr": tp, "sl_atr": sl,
                 **{f"train_{k}": v for k, v in a.items()}, **{f"test_{k}": v for k, v in b.items()}})
res = pd.DataFrame(rows)

show = ["setup", "tp_atr", "sl_atr", "train_trades", "train_win%", "train_avgR", "test_trades", "test_win%", "test_avgR"]
print(f"data {h.index[0]:%Y-%m-%d} .. {h.index[-1]:%Y-%m-%d}; train < {SPLIT:%Y-%m-%d} <= test\n")
print(res[show].round(3).to_string(index=False))

ok = res[(res["train_win%"] >= 65) & (res["train_avgR"] > 0)]
print("\ncandidates passing on TRAIN (win >= 65% and avgR > 0):", len(ok))
if len(ok):
    best = ok.sort_values("train_avgR", ascending=False).iloc[0]
    print("\nchosen on train:", best.setup, f"TP {best.tp_atr} ATR / SL {best.sl_atr} ATR")
    full = backtest(best.setup, best.tp_atr, best.sl_atr)
    for name, part in [("TRAIN", full[full.t < SPLIT]), ("TEST (unseen)", full[full.t >= SPLIT])]:
        s = summary(part)
        print(f"  {name:<14}" + "  ".join(f"{k} {v:.2f}" if isinstance(v, float) else f"{k} {v}" for k, v in s.items()))
    for side, g in full[full.t >= SPLIT].groupby("side"):
        print(f"  test {'BUY' if side == 1 else 'SELL'}: {len(g)} trades, win {100 * (g.r > 0).mean():.0f}%, avgR {g.r.mean():+.3f}")
