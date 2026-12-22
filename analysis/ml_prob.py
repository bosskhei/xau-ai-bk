"""Probability model: P(take-profit is hit before stop-loss) for BUY and SELL every hour.

Fixed in advance (not tuned on results):
  SL = 1.0 x ATR(H1), TP = 1.5 x ATR(H1), max 24 h, $0.30 spread, exits on 1-minute data
  trade only if the model's probability >= break-even probability + 5 points
  one trade at a time

Walk-forward: retrain every 3 months on all earlier data (the last 24 h before
each cut are dropped from training so no label peeks into the test period),
then predict the next 3 months. Only those predictions are scored.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier

sys.path.insert(0, str(Path(__file__).resolve().parent))
from walkforward import COMBOS, features, outcome_table  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8")
DATA = Path(__file__).resolve().parent.parent / "data"
SL_ATR, TP_ATR = 1.0, 1.5
COMBO = COMBOS.index((SL_ATR, TP_ATR))
MARGIN = 0.05
FIRST_TEST = pd.Timestamp("2021-01-01", tz="UTC")


def model_features(h1, f):
    c = h1.Close
    atr = f.atr
    ema = lambda n: c.ewm(span=n, adjust=False).mean()
    X = pd.DataFrame(index=h1.index)
    for n in (1, 4, 12, 24, 72):                       # recent moves in ATR units
        X[f"ret{n}"] = (c - c.shift(n)) / atr
    for n in (20, 50, 200):
        X[f"ema{n}"] = (c - ema(n)) / atr
    X["rsi2"] = f.rsi2 - 50
    d = c.diff()
    X["rsi14"] = 100 - 100 / (1 + d.clip(lower=0).ewm(alpha=1 / 14).mean() / (-d.clip(upper=0)).ewm(alpha=1 / 14).mean()) - 50
    X["z20"] = f.z
    X["trend"] = f.trend
    X["pos24"] = ((c - f.ll24) / (f.hh24 - f.ll24) - 0.5).clip(-1.5, 1.5)
    X["to_pdh"] = (f.pdh - c) / atr
    X["to_pdl"] = (c - f.pdl) / atr
    X["body"] = (c - h1.Open) / atr
    X["upwick"] = (h1.High - np.maximum(c, h1.Open)) / atr
    X["dnwick"] = (np.minimum(c, h1.Open) - h1.Low) / atr
    # unsigned context
    X["atr_rank"] = atr.rolling(24 * 60, min_periods=200).rank(pct=True)
    X["hour"] = (h1.index.hour + 1) % 24               # hour (UTC) at which the decision is made
    X["dow"] = h1.index.dayofweek
    return X


SIGNED = ["ret1", "ret4", "ret12", "ret24", "ret72", "ema20", "ema50", "ema200", "rsi2", "rsi14",
          "z20", "trend", "pos24", "body"]


def side_view(X, side):
    """Express every feature from the trade's point of view (up = good for this side)."""
    v = X.copy()
    if side == 1:  # short
        v[SIGNED] = -v[SIGNED]
        v["to_pdh"], v["to_pdl"] = X["to_pdl"], X["to_pdh"]
        v["upwick"], v["dnwick"] = X["dnwick"], X["upwick"]
    v["is_short"] = side
    return v


def main():
    m1 = pd.read_pickle(DATA / "xau_m1.pkl")
    h1 = pd.read_pickle(DATA / "xau_h1.pkl")
    f = features(h1)
    print("outcome table ...", flush=True)
    R, EXIT, ENTRY = outcome_table(h1, f, m1)
    X = model_features(h1, f)
    atr = f.atr.to_numpy()
    cost_r = 0.30 / (SL_ATR * atr)
    breakeven = (1 + cost_r) / (1 + TP_ATR / SL_ATR)

    rows = []
    for side in (0, 1):
        v = side_view(X, side)
        v["y"] = (R[:, side, COMBO] > 0).astype(float)
        v.loc[~np.isfinite(R[:, side, COMBO]), "y"] = np.nan
        v["r"] = R[:, side, COMBO]
        v["i"] = np.arange(len(v))
        rows.append(v)
    D = pd.concat(rows).dropna(subset=["y"]).dropna(subset=["ema200", "atr_rank"])
    feats = [c for c in D.columns if c not in ("y", "r", "i")]

    cuts = pd.date_range(FIRST_TEST, h1.index[-1], freq="3MS")
    preds = []
    for k, cut in enumerate(cuts):
        end = cuts[k + 1] if k + 1 < len(cuts) else h1.index[-1] + pd.Timedelta(hours=1)
        train = D[D.index < cut - pd.Timedelta(hours=24)]
        test = D[(D.index >= cut) & (D.index < end)]
        if len(test) == 0:
            continue
        clf = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.03, max_leaf_nodes=15,
                                             min_samples_leaf=300, l2_regularization=1.0, random_state=0)
        clf.fit(train[feats], train.y)
        preds.append(test.assign(p=clf.predict_proba(test[feats])[:, 1]))
        print(f"  trained to {cut:%Y-%m}: {len(train):,} rows, predicted {len(test):,}", flush=True)
    P = pd.concat(preds)
    P.to_pickle(DATA / "ml_predictions.pkl")

    print("\n=== calibration on unseen data (all hours, both sides) ===")
    P["bin"] = pd.cut(P.p, [0, .3, .35, .4, .45, .5, .55, .6, .7, 1])
    cal = P.groupby("bin", observed=True).agg(n=("y", "size"), said=("p", "mean"), happened=("y", "mean"))
    print((cal.assign(said=lambda d: 100 * d.said, happened=lambda d: 100 * d.happened)).round(1).to_string())
    print(f"base rate TP-before-SL: {100 * P.y.mean():.1f}%  (break-even about {100 * np.nanmedian(breakeven):.1f}%)")

    # trading rule: best side per hour, needs p >= break-even + margin, one trade at a time
    P["be"] = breakeven[P.i.to_numpy()]
    best = P.sort_values("p", ascending=False).groupby(level=0).head(1).sort_index()
    for margin in (0.0, 0.05, 0.10):
        cand = best[best.p >= best.be + margin]
        taken, busy = [], -1
        for t, row in cand.iterrows():
            i, side = int(row.i), int(row.is_short)
            if ENTRY[i] <= busy:
                continue
            taken.append((t, side, row.p, row.r))
            busy = EXIT[i, side, COMBO]
        T = pd.DataFrame(taken, columns=["t", "side", "p", "r"])
        eq = T.r.cumsum()
        tag = " <- rule fixed in advance" if margin == MARGIN else ""
        print(f"\n=== threshold: break-even + {int(margin * 100)} pts{tag} ===")
        print(f"trades {len(T)}, win {100 * (T.r > 0).mean():.1f}%, model said {100 * T.p.mean():.1f}%, "
              f"avg {T.r.mean():+.3f}R, total {T.r.sum():+.1f}R, max drawdown {(eq.cummax() - eq).max():.1f}R, "
              f"BUY {100 * (T.side == 0).mean():.0f}%")
        y = T.groupby(T.t.dt.year).agg(trades=("r", "size"), R=("r", "sum"), win=("r", lambda r: 100 * (r > 0).mean()))
        print(y.round(1).to_string())
        if margin == MARGIN:
            T.to_csv(DATA / "ml_trades.csv", index=False)


if __name__ == "__main__":
    main()
