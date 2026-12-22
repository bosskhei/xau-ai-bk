"""ML for limit orders valid 1 hour, on 1-minute XAUUSD 2019-2026.

Every closed H1 candle, for BUY and SELL, a limit order sits OFFSET x ATR better than
the close for 1 hour. If filled: SL and TP in ATR units, max 24 h, $0.30 spread.
Stop is checked from the fill minute itself; the target only from the next minute
(conservative). Unfilled orders cost nothing.

A model per setting (offset, SL, TP) learns P(win | filled) from 22 features.
Walk-forward: retrain every 3 months on all earlier data, predict the next 3 months.

Honest test:
  1. choose ONE setting + probability threshold using predictions for 2021-2024 only
  2. report that single choice on 2025-01 .. 2026-11, which played no part in choosing
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier

sys.path.insert(0, str(Path(__file__).resolve().parent))
from walkforward import features  # noqa: E402
from ml_prob import model_features, side_view  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8")
DATA = Path(__file__).resolve().parent.parent / "data"
OFFSETS = [0.25, 0.5]
SLS = [1.0, 1.5]
TPS = [1.0, 1.5, 2.0]
MARGINS = [0.03, 0.06, 0.10]
SPREAD = 0.30
SELECT_END = pd.Timestamp("2025-01-01", tz="UTC")
FIRST_TEST = pd.Timestamp("2021-01-01", tz="UTC")
HOUR, DAY = 3600 * 10**9, 24 * 3600 * 10**9


def limit_outcomes(h1, atr, m1):
    T = m1.index.asi8
    H, L, C = (m1[k].to_numpy(np.float64) for k in ["High", "Low", "Close"])
    close = h1.Close.to_numpy()
    starts = (h1.index + pd.Timedelta(hours=1)).asi8
    n = len(h1)
    combos = [(s, t) for s in SLS for t in TPS]
    sl_m = np.array([c[0] for c in combos])
    tp_m = np.array([c[1] for c in combos])
    R = np.full((n, 2, len(OFFSETS), len(combos)), np.nan)
    EXIT = np.full((n, 2, len(OFFSETS), len(combos)), -1, np.int64)
    FILL = np.full((n, 2, len(OFFSETS)), -1, np.int64)
    j0s, jfs = np.searchsorted(T, starts), np.searchsorted(T, starts + HOUR)
    for i in range(n):
        j0, jf = j0s[i], jfs[i]
        a = atr[i]
        if j0 >= len(T) or T[j0] - starts[i] > 5 * 60 * 10**9 or jf <= j0 or not np.isfinite(a):
            continue
        for side, sgn in ((0, 1), (1, -1)):
            for oi, off in enumerate(OFFSETS):
                e = close[i] - sgn * off * a
                hit = (L[j0:jf] <= e) if sgn == 1 else (H[j0:jf] >= e)
                if not hit.any():
                    continue
                f = j0 + int(np.argmax(hit))
                j1 = np.searchsorted(T, T[f] + DAY)
                m = j1 - f
                if m < 30:
                    continue
                FILL[i, side, oi] = f
                if sgn == 1:
                    adv = -np.minimum.accumulate(L[f:j1] - e)
                    fav_raw = H[f:j1] - e
                else:
                    adv = np.maximum.accumulate(H[f:j1] - e)
                    fav_raw = e - L[f:j1]
                fav_raw = fav_raw.copy()
                fav_raw[0] = 0.0
                fav = np.maximum.accumulate(fav_raw)
                sl, tp = sl_m * a, tp_m * a
                k_sl, k_tp = np.searchsorted(adv, sl), np.searchsorted(fav, tp)
                last = (C[j1 - 1] - e) * sgn
                r = np.where((k_sl <= k_tp) & (k_sl < m), -1.0, np.where(k_tp < m, tp / sl, last / sl))
                R[i, side, oi] = r - SPREAD / sl
                EXIT[i, side, oi] = f + np.minimum(np.minimum(k_sl, k_tp), m - 1)
    return R, EXIT, FILL, combos


def main():
    m1 = pd.read_pickle(DATA / "xau_m1.pkl")
    h1 = pd.read_pickle(DATA / "xau_h1.pkl")
    f = features(h1)
    atr = f.atr.to_numpy()
    print("limit-order outcomes on 1-minute data ...", flush=True)
    R, EXIT, FILL, combos = limit_outcomes(h1, atr, m1)
    X = model_features(h1, f)
    views = [side_view(X, s) for s in (0, 1)]
    feats = list(views[0].columns)
    idx = np.arange(len(h1))
    cuts = pd.date_range(FIRST_TEST, h1.index[-1], freq="3MS")

    results = []
    for oi, off in enumerate(OFFSETS):
        for ci, (sl, tp) in enumerate(combos):
            parts = []
            for s in (0, 1):
                v = views[s].assign(r=R[:, s, oi, ci], i=idx)
                parts.append(v[np.isfinite(v.r)])
            D = pd.concat(parts).dropna(subset=["ema200", "atr_rank"])
            D["y"] = (D.r > 0).astype(int)
            preds = []
            for k, cut in enumerate(cuts):
                end = cuts[k + 1] if k + 1 < len(cuts) else h1.index[-1] + pd.Timedelta(hours=1)
                tr = D[D.index < cut - pd.Timedelta(hours=26)]
                te = D[(D.index >= cut) & (D.index < end)]
                if len(te) == 0:
                    continue
                clf = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.04, max_leaf_nodes=15,
                                                     min_samples_leaf=300, l2_regularization=1.0, random_state=0)
                clf.fit(tr[feats], tr.y)
                preds.append(te.assign(p=clf.predict_proba(te[feats])[:, 1]))
            P = pd.concat(preds)
            P["be"] = (1 + SPREAD / (sl * atr[P.i.to_numpy()])) / (1 + tp / sl)
            for margin in MARGINS:
                cand = P[P.p >= P.be + margin].copy()
                cand["edge"] = cand.p - cand.be
                cand = cand.sort_values("edge", ascending=False).groupby(level=0).head(1).sort_index()
                taken, busy = [], -1
                for t, row in cand.iterrows():
                    i, s = int(row.i), int(row.is_short)
                    if FILL[i, s, oi] <= busy:
                        continue
                    taken.append((t, s, row.p, row.r))
                    busy = EXIT[i, s, oi, ci]
                Tt = pd.DataFrame(taken, columns=["t", "side", "p", "r"])
                for period, mask in (("sel", Tt.t < SELECT_END), ("hold", Tt.t >= SELECT_END)):
                    g = Tt[mask]
                    eq = g.r.cumsum()
                    results.append(dict(offset=off, sl=sl, tp=tp, margin=margin, period=period, n=len(g),
                                        win=100 * (g.r > 0).mean() if len(g) else np.nan,
                                        said=100 * g.p.mean() if len(g) else np.nan,
                                        avg=g.r.mean() if len(g) else np.nan, total=g.r.sum(),
                                        dd=(eq.cummax() - eq).max() if len(g) else 0.0,
                                        buy=100 * (g.side == 0).mean() if len(g) else np.nan))
                if margin == MARGINS[0]:
                    pass
                Tt.to_csv(DATA / f"mlL_trades_o{off}_s{sl}_t{tp}_m{margin}.csv", index=False)
            print(f"  done offset {off} SL {sl} TP {tp}", flush=True)

    res = pd.DataFrame(results)
    res.to_csv(DATA / "ml_limit_results.csv", index=False)
    sel = res[res.period == "sel"].copy()
    sel["score"] = np.where(sel.n >= 150, sel.avg * np.sqrt(sel.n), -np.inf)
    best = sel.sort_values("score", ascending=False).iloc[0]
    key = ["offset", "sl", "tp", "margin"]
    hold = res[res.period == "hold"].set_index(key)
    print("\n=== chosen on 2021-2024 only ===")
    print(best[key + ["n", "win", "said", "avg", "total", "dd", "buy"]].to_string())
    print("\n=== same choice on 2025-01 .. 2026-11 (never used for choosing) ===")
    print(hold.loc[tuple(best[key])].to_string())
    pos = sel[(sel.n >= 150) & (sel.avg > 0)]
    print(f"\nsettings positive in 2021-2024: {len(pos)}/{len(sel)}; "
          f"of those also positive in hold-out: {(hold.loc[[tuple(r) for r in pos[key].to_numpy()]].avg > 0).sum()}")
    print("\ntop 8 by selection score (sel | hold avgR):")
    top = sel.sort_values("score", ascending=False).head(8)
    for _, r in top.iterrows():
        h = hold.loc[tuple(r[key])]
        print(f"  off {r.offset} SL {r.sl} TP {r.tp} m {r.margin}: sel n={r.n} avg {r.avg:+.3f} win {r.win:.0f}% | "
              f"hold n={h.n} avg {h.avg:+.3f} win {h.win:.0f}% total {h.total:+.1f}R")


if __name__ == "__main__":
    main()
