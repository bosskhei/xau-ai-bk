"""Signal every candle, trade must be closed by the end of that candle.

Timeframes: H1 (close at XX:59) and M30 (close at XX:29 / XX:59).
At each closed candle, for BUY and SELL:
  entry "market": next minute's open
  entry "limit" : limit 0.2 x ATR better than the close, valid until the candle ends
exit: SL or TP (in ATR of that timeframe), otherwise the close of the candle's last minute.
$0.30 spread. Stop checked from the fill minute itself, target only from the next minute.
Trades never overlap (each lives inside one candle).

Model: gradient-boosted regressor of the trade's R, one per setting, retrained every
January on all earlier data (expanding), predicting that year.
Honest test: choose ONE (timeframe, entry, SL, TP, threshold) on 2021-2024 predictions,
then report that choice on 2025-01 .. 2026-11.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

sys.path.insert(0, str(Path(__file__).resolve().parent))
from walkforward import features  # noqa: E402
from ml_prob import model_features, side_view  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8")
DATA = Path(__file__).resolve().parent.parent / "data"
SPREAD = 0.30
LIMIT_OFF = 0.2
SLS = [0.5, 0.75, 1.0]
TPS = [0.5, 0.75, 1.0]
COMBOS = [(s, t) for s in SLS for t in TPS]
MARGINS = [None, 0.0, 0.05, 0.10]       # None = trade every candle, best side
SELECT_END = pd.Timestamp("2025-01-01", tz="UTC")
YEARS = list(range(2021, 2027))


def outcomes(bars, atr, m1, tf):
    T = m1.index.asi8
    O, H, L, C = (m1[k].to_numpy(np.float64) for k in ["Open", "High", "Low", "Close"])
    close = bars.Close.to_numpy()
    starts = (bars.index + tf).asi8
    j0s, j1s = np.searchsorted(T, starts), np.searchsorted(T, starts + tf.value)
    sl_m = np.array([c[0] for c in COMBOS])
    tp_m = np.array([c[1] for c in COMBOS])
    n = len(bars)
    R = np.full((n, 2, 2, len(COMBOS)), np.nan)   # bar, side, entry(0 market / 1 limit), combo
    for i in range(n):
        j0, j1 = j0s[i], j1s[i]
        a = atr[i]
        if j1 - j0 < tf.value / 60e9 * 0.6 or not np.isfinite(a) or a <= 0:
            continue
        sl, tp = sl_m * a, tp_m * a
        for side, sgn in ((0, 1), (1, -1)):
            for entry in (0, 1):
                if entry == 0:
                    f, e = j0, O[j0]
                else:
                    e = close[i] - sgn * LIMIT_OFF * a
                    hit = (L[j0:j1] <= e) if sgn == 1 else (H[j0:j1] >= e)
                    if not hit.any():
                        continue
                    f = j0 + int(np.argmax(hit))
                if sgn == 1:
                    adv = -np.minimum.accumulate(L[f:j1] - e)
                    fav = (H[f:j1] - e).copy()
                else:
                    adv = np.maximum.accumulate(H[f:j1] - e)
                    fav = (e - L[f:j1]).copy()
                if entry == 1:
                    fav[0] = 0.0
                fav = np.maximum.accumulate(fav)
                m = j1 - f
                k_sl, k_tp = np.searchsorted(adv, sl), np.searchsorted(fav, tp)
                last = (C[j1 - 1] - e) * sgn
                r = np.where((k_sl <= k_tp) & (k_sl < m), -1.0, np.where(k_tp < m, tp / sl, last / sl))
                R[i, side, entry] = r - SPREAD / sl
    return R


def run_tf(name, tf, m1):
    bars = m1.resample(tf).agg({"Open": "first", "High": "max", "Low": "min", "Close": "last"}).dropna()
    f = features(bars)
    atr = f.atr.to_numpy()
    print(f"[{name}] outcomes for {len(bars):,} candles ...", flush=True)
    R = outcomes(bars, atr, m1, tf)
    X = model_features(bars, f)
    X["cost"] = SPREAD / f.atr
    views = [side_view(X, s) for s in (0, 1)]
    feats = list(views[0].columns)
    idx = np.arange(len(bars))
    rows = []
    for entry, ename in ((0, "market"), (1, "limit")):
        for ci, (sl, tp) in enumerate(COMBOS):
            parts = [views[s].assign(r=R[:, s, entry, ci], i=idx) for s in (0, 1)]
            D = pd.concat([p[np.isfinite(p.r)] for p in parts]).dropna(subset=["ema200", "atr_rank"])
            D["r"] = D.r.clip(-1.5, None)
            preds = []
            for y in YEARS:
                cut, end = pd.Timestamp(f"{y}-01-01", tz="UTC"), pd.Timestamp(f"{y + 1}-01-01", tz="UTC")
                tr, te = D[D.index < cut - 2 * tf], D[(D.index >= cut) & (D.index < end)]
                if len(te) == 0:
                    continue
                reg = HistGradientBoostingRegressor(max_iter=150, learning_rate=0.04, max_leaf_nodes=15,
                                                    min_samples_leaf=500, l2_regularization=1.0, random_state=0)
                reg.fit(tr[feats], tr.r)
                preds.append(te.assign(pr=reg.predict(te[feats])))
            P = pd.concat(preds)
            best = P.sort_values("pr", ascending=False).groupby(level=0).head(1)
            for margin in MARGINS:
                g0 = best if margin is None else best[best.pr > margin]
                for period, g in (("sel", g0[g0.index < SELECT_END]), ("hold", g0[g0.index >= SELECT_END])):
                    rows.append(dict(tf=name, entry=ename, sl=sl, tp=tp, margin=str(margin), period=period,
                                     n=len(g), per_day=len(g) / max(1, g.index.normalize().nunique()),
                                     win=100 * (g.r > 0).mean() if len(g) else np.nan,
                                     tp_hit=100 * (g.r >= tp / sl - SPREAD / (sl * atr[g.i.to_numpy()]) - 1e-9).mean() if len(g) else np.nan,
                                     avg=g.r.mean() if len(g) else np.nan, total=g.r.sum(),
                                     dd=(g.r.cumsum().cummax() - g.r.cumsum()).max() if len(g) else 0.0,
                                     buy=100 * (g.is_short == 0).mean() if len(g) else np.nan))
                if margin is not None:
                    g0[["is_short", "pr", "r"]].to_csv(DATA / f"mlI_{name}_{ename}_s{sl}_t{tp}_m{margin}.csv")
            print(f"  [{name}] {ename} SL {sl} TP {tp} done", flush=True)
    return rows


def main():
    m1 = pd.read_pickle(DATA / "xau_m1.pkl")
    rows = run_tf("H1", pd.Timedelta(hours=1), m1) + run_tf("M30", pd.Timedelta(minutes=30), m1)
    res = pd.DataFrame(rows)
    res.to_csv(DATA / "ml_intrabar_results.csv", index=False)
    key = ["tf", "entry", "sl", "tp", "margin"]
    sel = res[res.period == "sel"].copy()
    hold = res[res.period == "hold"].set_index(key)
    sel["score"] = np.where(sel.n >= 300, sel.avg * np.sqrt(sel.n), -np.inf)
    pd.set_option("display.width", 200)
    cols = ["n", "per_day", "win", "avg", "total", "dd", "buy"]
    print("\n=== trade EVERY candle (best side), top by 2021-2024 ===")
    ev = sel[sel.margin == "None"].sort_values("avg", ascending=False).head(5)
    for _, r in ev.iterrows():
        h = hold.loc[tuple(r[key])]
        print(f"  {r.tf} {r.entry} SL{r.sl} TP{r.tp}: sel avg {r.avg:+.3f} win {r.win:.0f}% | hold n={h.n} avg {h.avg:+.3f} "
              f"win {h.win:.0f}% total {h.total:+.1f}R dd {h.dd:.1f}")
    best = sel.sort_values("score", ascending=False).iloc[0]
    print("\n=== chosen on 2021-2024 only ===")
    print(best[key + cols].to_string())
    print("\n=== that choice on 2025-01 .. 2026-11 ===")
    print(hold.loc[tuple(best[key])][cols].to_string())
    ok = sel[(sel.n >= 300) & (sel.avg > 0)]
    print(f"\nsettings positive in 2021-2024 (n>=300): {len(ok)}/{len(sel)}; also positive in hold-out: "
          f"{(hold.loc[[tuple(r) for r in ok[key].to_numpy()]].avg > 0).sum() if len(ok) else 0}")
    print("\ntop 10 by selection score:")
    for _, r in sel.sort_values("score", ascending=False).head(10).iterrows():
        h = hold.loc[tuple(r[key])]
        print(f"  {r.tf} {r.entry} SL{r.sl} TP{r.tp} m{r.margin}: sel n={r.n} avg {r.avg:+.3f} win {r.win:.0f}% | "
              f"hold n={h.n} ({h.per_day:.1f}/day) avg {h.avg:+.3f} win {h.win:.0f}% total {h.total:+.1f}R dd {h.dd:.1f}")


if __name__ == "__main__":
    main()
