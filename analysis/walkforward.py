"""Walk-forward "learning" on 8 years of 1-minute XAUUSD.

Every month the engine looks back 12 months, picks the strategy that would have
done best there, and trades it in the next month, which it has not seen. Only
those next-month results count. If nothing was profitable in the look-back,
it stays out for the month.

Strategy menu (signals on closed H1 candles, H4 trend filter, entry at the next
minute's open, exits replayed on 1-minute candles, max 24 h, one trade at a time):
  rsi2_<th>      RSI(2) below th (buy) / above 100-th (sell) in the trend direction
  bband_<k>      close outside a k-sigma Bollinger band, against the move, in trend direction
  brk_<n>        close above the n-hour high (buy) / below the n-hour low (sell), with trend
  sweep          wick through yesterday's low/high and close back inside (no trend filter)
each combined with SL in {1, 1.5, 2} ATR and TP in {0.5, 1, 1.5, 2, 3} ATR.

Costs: $0.30 spread per trade. A minute that touches both stop and target counts
as a stop.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.stdout.reconfigure(encoding="utf-8")
DATA = Path(__file__).resolve().parent.parent / "data"
SPREAD = 0.30
HOLD = pd.Timedelta(hours=24)
SL_ATR = [1.0, 1.5, 2.0]
TP_ATR = [0.5, 1.0, 1.5, 2.0, 3.0]
COMBOS = [(s, t) for s in SL_ATR for t in TP_ATR]
TRAIN_MONTHS = 12
MIN_TRAIN_TRADES = 30


def features(h1):
    c = h1.Close
    ema = lambda s, n: s.ewm(span=n, adjust=False).mean()
    tr = pd.concat([h1.High - h1.Low, (h1.High - c.shift()).abs(), (h1.Low - c.shift()).abs()], axis=1).max(axis=1)
    f = pd.DataFrame(index=h1.index)
    f["atr"] = tr.ewm(alpha=1 / 14, adjust=False).mean()
    d = c.diff()
    up, dn = d.clip(lower=0).ewm(alpha=0.5, adjust=False).mean(), (-d.clip(upper=0)).ewm(alpha=0.5, adjust=False).mean()
    f["rsi2"] = 100 - 100 / (1 + up / dn.replace(0, 1e-9))
    sma, sd = c.rolling(20).mean(), c.rolling(20).std()
    f["z"] = (c - sma) / sd
    h4 = c.resample("4h").last().dropna()
    f["trend"] = np.sign(ema(h4, 50) - ema(h4, 200)).shift(1).reindex(h1.index, method="ffill")
    for n in (24, 48):
        f[f"hh{n}"] = h1.High.shift(1).rolling(n).max()
        f[f"ll{n}"] = h1.Low.shift(1).rolling(n).min()
    day = h1.index.floor("D")
    daily = h1.groupby(day).agg(H=("High", "max"), L=("Low", "min")).shift(1)
    f["pdh"], f["pdl"] = daily.H.reindex(day).to_numpy(), daily.L.reindex(day).to_numpy()
    f["close"], f["high"], f["low"] = c, h1.High, h1.Low
    return f


def signals(f):
    t = f.trend
    s = {}
    for th in (5, 10, 20):
        s[f"rsi2_{th}"] = ((t > 0) & (f.rsi2 < th), (t < 0) & (f.rsi2 > 100 - th))
    for k in (2.0, 2.5):
        s[f"bband_{k}"] = ((t > 0) & (f.z < -k), (t < 0) & (f.z > k))
    for n in (24, 48):
        s[f"brk_{n}"] = ((t > 0) & (f.close > f[f"hh{n}"]), (t < 0) & (f.close < f[f"ll{n}"]))
    s["sweep"] = ((f.low < f.pdl) & (f.close > f.pdl), (f.high > f.pdh) & (f.close < f.pdh))
    return {k: (np.asarray(a.fillna(False), bool), np.asarray(b.fillna(False), bool)) for k, (a, b) in s.items()}


def outcome_table(h1, f, m1):
    """R and exit position for entering at every H1 close, both sides, every SL/TP combo."""
    T = m1.index.asi8
    O, H, L, C = (m1[k].to_numpy(np.float64) for k in ["Open", "High", "Low", "Close"])
    n, k = len(h1), len(COMBOS)
    R = np.full((n, 2, k), np.nan)
    EXIT = np.zeros((n, 2, k), np.int64)
    ENTRY = np.full(n, -1, np.int64)
    sl_mult = np.array([c[0] for c in COMBOS])
    tp_mult = np.array([c[1] for c in COMBOS])
    atr = f.atr.to_numpy()
    starts = (h1.index + pd.Timedelta(hours=1)).asi8
    j0s = np.searchsorted(T, starts)
    j1s = np.searchsorted(T, starts + HOLD.value)
    for i in range(n):
        j0, j1 = j0s[i], j1s[i]
        if j0 >= len(T) or T[j0] - starts[i] > 5 * 60 * 1e9 or j1 - j0 < 30 or not np.isfinite(atr[i]):
            continue
        ENTRY[i] = j0
        e = O[j0]
        sl, tp = sl_mult * atr[i], tp_mult * atr[i]
        hi, lo = H[j0:j1] - e, L[j0:j1] - e
        for side, (adverse, favour) in enumerate([(-np.minimum.accumulate(lo), np.maximum.accumulate(hi)),
                                                  (np.maximum.accumulate(hi), -np.minimum.accumulate(lo))]):
            k_sl = np.searchsorted(adverse, sl)
            k_tp = np.searchsorted(favour, tp)
            m = j1 - j0
            last = (C[j1 - 1] - e) * (1 if side == 0 else -1)
            r = np.where((k_sl <= k_tp) & (k_sl < m), -1.0,
                         np.where(k_tp < m, tp / sl, last / sl))
            R[i, side] = r - SPREAD / sl
            EXIT[i, side] = j0 + np.minimum(np.minimum(k_sl, k_tp), m - 1)
    return R, EXIT, ENTRY


def strategy_trades(sig_long, sig_short, R, EXIT, ENTRY, combo, times):
    rows, busy_until = [], -1
    cand = np.where((sig_long | sig_short) & (ENTRY >= 0))[0]
    for i in cand:
        if ENTRY[i] <= busy_until:
            continue
        side = 0 if sig_long[i] else 1
        r = R[i, side, combo]
        if not np.isfinite(r):
            continue
        rows.append((times[i], side, r))
        busy_until = EXIT[i, side, combo]
    return pd.DataFrame(rows, columns=["t", "side", "r"])


def main():
    m1 = pd.read_pickle(DATA / "xau_m1.pkl")
    h1 = pd.read_pickle(DATA / "xau_h1.pkl")
    f = features(h1)
    sig = signals(f)
    print("building outcome table on 1-minute data ...", flush=True)
    R, EXIT, ENTRY = outcome_table(h1, f, m1)
    times = h1.index
    trades = {}
    for name, (lo, sh) in sig.items():
        for ci, (s, t) in enumerate(COMBOS):
            trades[(name, s, t)] = strategy_trades(lo, sh, R, EXIT, ENTRY, ci, times)
    pd.to_pickle(trades, DATA / "wf_trades.pkl")

    months = pd.date_range("2020-01-01", h1.index[-1].strftime("%Y-%m-01"), freq="MS", tz="UTC")
    results = {}
    for family, keep in [("all", lambda k: True), ("highwin", lambda k: k[2] <= k[1])]:
        log, oos = [], []
        for m in months:
            tr0, tr1, te1 = m - pd.DateOffset(months=TRAIN_MONTHS), m, m + pd.DateOffset(months=1)
            best, best_score = None, 0.0
            for key, t in trades.items():
                if not keep(key):
                    continue
                w = t[(t.t >= tr0) & (t.t < tr1)]
                if len(w) < MIN_TRAIN_TRADES or w.r.mean() <= 0:
                    continue
                score = w.r.mean() * np.sqrt(len(w))   # rewards edge that is consistent, not lucky
                if score > best_score:
                    best, best_score = key, score
            if best is None:
                log.append((m, "flat", 0, np.nan, 0.0))
                continue
            t = trades[best]
            got = t[(t.t >= tr1) & (t.t < te1)]
            oos.append(got.assign(strategy=str(best)))
            log.append((m, f"{best[0]} SL{best[1]} TP{best[2]}", len(got),
                        100 * (got.r > 0).mean() if len(got) else np.nan, got.r.sum()))
        o = pd.concat(oos) if oos else pd.DataFrame(columns=["t", "side", "r"])
        lg = pd.DataFrame(log, columns=["month", "chosen", "trades", "win%", "R"])
        results[family] = (o, lg)

    for family, (o, lg) in results.items():
        eq = o.r.cumsum()
        yearly = o.groupby(o.t.dt.year).r.agg(["count", "sum", lambda r: 100 * (r > 0).mean()])
        yearly.columns = ["trades", "R", "win%"]
        print(f"\n================ family: {family}  (only unseen-month results) ================")
        print(f"trades {len(o)}, win {100 * (o.r > 0).mean():.1f}%, avg {o.r.mean():+.3f}R, total {o.r.sum():+.1f}R, "
              f"max drawdown {(eq.cummax() - eq).max():.1f}R, months traded {int((lg.chosen != 'flat').sum())}/{len(lg)}, "
              f"profitable months {(lg.R > 0).sum()}/{int((lg.chosen != 'flat').sum())}")
        print(yearly.round(2).to_string())
        print("most chosen:", lg.chosen.value_counts().head(5).to_dict())
        lg.to_csv(DATA / f"wf_log_{family}.csv", index=False)


if __name__ == "__main__":
    main()
