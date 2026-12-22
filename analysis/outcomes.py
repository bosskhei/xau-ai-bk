"""Replay every copied signal on real gold prices and measure what actually happened.

Prices: Yahoo GC=F (gold futures). The channel quotes spot XAUUSD, so each day's
futures-minus-spot gap is estimated from the "market" price written in the
signals and added to every level before replaying.

5-minute candles are used where Yahoo has them (last ~60 days); 1-hour candles
elsewhere. Inside one candle the order of high and low is unknown, so a candle
that touches both the stop and a target is counted as a stop (conservative) and
also reported separately as "ambiguous".
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yfinance as yf

sys.stdout.reconfigure(encoding="utf-8")
HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "data"
LIMIT_VALID_H = 1     # assume a limit lives until the next hourly signal
MAX_HOLD_H = 24
SPREAD = 0.30


def prices(interval, period):
    cache = DATA / f"gc_{interval}.pkl"
    df = None
    for _ in range(3):
        df = yf.download("GC=F", period=period, interval=interval, progress=False,
                         auto_adjust=False, timeout=60)
        if df is not None and not df.empty:
            break
    if df is None or df.empty:
        return pd.read_pickle(cache)
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df = df[["Open", "High", "Low", "Close"]].dropna()
    df.index = pd.to_datetime(df.index, utc=True)
    df.to_pickle(cache)
    return df


def load_signals(path):
    d = pd.read_csv(path, sep="\t", dtype=str)
    for c in ["prob", "entry", "market", "sl", "tp1", "tp2"]:
        d[c] = pd.to_numeric(d[c], errors="coerce")
    d["sgn"] = d.side.map({"BUY": 1, "SELL": -1})
    d["t"] = pd.to_datetime(d.time).dt.tz_localize("Asia/Jakarta").dt.tz_convert("UTC")
    d["ref"] = d.market.fillna(d.entry)
    return d.dropna(subset=["t", "entry", "sl", "tp1"]).sort_values("t").reset_index(drop=True)


def price_at(h1, t):
    i = h1.index.searchsorted(t)
    return h1.Open.iloc[i] if i < len(h1) and h1.index[i] - t < pd.Timedelta(hours=2) else np.nan


def replay(sig, bars):
    """Returns dict(status, tp1, tp2, ambiguous, mfe, mae) in USD of the gold price."""
    s, e = sig.sgn, sig.entry_gc
    sl, tp1, tp2 = sig.sl_gc, sig.tp1_gc, sig.tp2_gc
    w = bars[(bars.index >= sig.t) & (bars.index < sig.t + pd.Timedelta(hours=MAX_HOLD_H + LIMIT_VALID_H))]
    if len(w) == 0:
        return {"status": "nodata"}
    H, L = w.High.to_numpy(), w.Low.to_numpy()
    idx = w.index
    start = 0
    if sig.otype == "L":
        deadline = sig.t + pd.Timedelta(hours=LIMIT_VALID_H)
        fill = None
        for k in range(len(w)):
            if idx[k] >= deadline:
                break
            if (L[k] <= e) if s == 1 else (H[k] >= e):
                fill = k
                break
        if fill is None:
            return {"status": "unfilled"}
        start = fill
    hit1 = hit2 = amb = False
    for k in range(start, len(w)):
        stop_hit = (L[k] <= sl) if s == 1 else (H[k] >= sl)
        t1 = (H[k] >= tp1) if s == 1 else (L[k] <= tp1)
        t2 = (H[k] >= tp2) if s == 1 else (L[k] <= tp2)
        if k == start and sig.otype == "L":
            t1 = t2 = False          # can't know if the target came after the fill
        if stop_hit:
            if (t1 and not hit1) or (t2 and not hit2):
                amb = True
            return {"status": "done", "tp1": hit1, "tp2": hit2, "stop": True, "ambiguous": amb}
        hit1 |= t1
        hit2 |= t2
        if hit2:
            return {"status": "done", "tp1": True, "tp2": True, "stop": False, "ambiguous": False}
    return {"status": "done", "tp1": hit1, "tp2": hit2, "stop": False, "ambiguous": False}


def main():
    sig = load_signals(DATA / "telegram_history.tsv")
    h1 = prices("1h", "730d")
    m5 = prices("5m", "60d")

    # futures-minus-spot gap, per day, from the channel's own price quotes
    sig["gc_at"] = [price_at(h1, t) for t in sig.t]
    sig["gap"] = sig.gc_at - sig.ref
    day = sig.t.dt.floor("D")
    sig["gap_day"] = sig.groupby(day).gap.transform("median")
    print("futures - spot gap (USD), by month:")
    print(sig.groupby(sig.t.dt.strftime("%Y-%m")).gap.median().round(1).to_string())
    for c in ["entry", "sl", "tp1", "tp2"]:
        sig[c + "_gc"] = sig[c] + sig.gap_day

    rows = []
    m5_start = m5.index[0]
    for r in sig.itertuples():
        bars, res_name = (m5, "5m") if r.t >= m5_start + pd.Timedelta(minutes=5) else (h1, "1h")
        out = replay(r, bars)
        out.update({"id": r.id, "fmt": r.fmt, "t": r.t, "side": r.side, "prob": r.prob,
                    "strength": r.strength, "zone": r.zone, "otype": r.otype, "res": res_name,
                    "risk": abs(r.entry - r.sl), "rr1": abs(r.tp1 - r.entry) / abs(r.entry - r.sl),
                    "rr2": abs(r.tp2 - r.entry) / abs(r.entry - r.sl)})
        rows.append(out)
    o = pd.DataFrame(rows)
    o.to_csv(DATA / "signal_outcomes.csv", index=False)

    done = o[o.status == "done"].copy()
    for c in ["tp1", "tp2", "stop", "ambiguous"]:
        done[c] = done[c].astype(bool)
    # result in R for "close everything at TP1" and for "half at TP1, rest at TP2, SL to entry"
    done["r_tp1"] = np.where(done.tp1, done.rr1, np.where(done.stop, -1, 0)) - SPREAD / done.risk
    half_rest = np.where(done.tp2, done.rr2, 0)
    done["r_split"] = np.where(done.tp1, 0.5 * done.rr1 + 0.5 * half_rest,
                               np.where(done.stop, -1, 0)) - SPREAD / done.risk

    def table(g):
        return pd.Series({"n": len(g), "TP1%": 100 * g.tp1.mean(), "TP2%": 100 * g.tp2.mean(),
                          "SL%": 100 * (g.stop & ~g.tp1).mean(), "ambig%": 100 * g.ambiguous.mean(),
                          "avgR_TP1": g.r_tp1.mean(), "avgR_split": g.r_split.mean()})

    print("\nstatus:", o.groupby(["fmt", "res"]).status.value_counts().to_dict())
    print("\n=== per format / candle size ===")
    print(done.groupby(["fmt", "res"]).apply(table, include_groups=False).round(2).to_string())
    s5 = done[(done.fmt == "S") & (done.res == "5m")]
    print(f"\n=== SMC REAL on 5m candles ({len(s5)} filled signals) ===")
    print("by stated probability:")
    s5 = s5.assign(pbin=pd.cut(s5.prob, [49, 55, 60, 65, 70, 80]))
    print(s5.groupby("pbin", observed=True).apply(table, include_groups=False).round(2).to_string())
    print("\nby strength:")
    print(s5.groupby("strength").apply(table, include_groups=False).round(2).to_string())
    print("\nby side:")
    print(s5.groupby("side").apply(table, include_groups=False).round(2).to_string())
    print("\nby zone:")
    print(s5.groupby("zone").apply(table, include_groups=False).round(2).to_string())
    print("\nfill rate of limits (5m):",
          round((o[(o.fmt == "S") & (o.res == "5m") & (o.otype == "L")].status == "done").mean() * 100, 1), "%")


if __name__ == "__main__":
    main()
