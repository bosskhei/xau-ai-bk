"""Combine the HistData zips into one clean 1-minute XAUUSD file (UTC) plus H1 candles."""
import io
import zipfile
from pathlib import Path

import pandas as pd

DATA = Path(__file__).resolve().parent.parent / "data"
frames = []
for z in sorted((DATA / "histdata").glob("XAUUSD_M1_*.zip")):
    with zipfile.ZipFile(z) as zf:
        name = next(n for n in zf.namelist() if n.endswith(".csv"))
        df = pd.read_csv(io.BytesIO(zf.read(name)), sep=";", header=None,
                         names=["ts", "Open", "High", "Low", "Close", "Vol"])
    frames.append(df)
m1 = pd.concat(frames, ignore_index=True)
# HistData uses EST with no daylight saving = UTC-5 all year
m1.index = pd.to_datetime(m1.ts, format="%Y%m%d %H%M%S") + pd.Timedelta(hours=5)
m1.index = m1.index.tz_localize("UTC")
m1 = m1[["Open", "High", "Low", "Close"]].astype("float32")
m1 = m1[~m1.index.duplicated()].sort_index()
bad = (m1.High < m1.Low) | (m1.High < m1[["Open", "Close"]].max(axis=1)) | (m1.Low > m1[["Open", "Close"]].min(axis=1))
m1 = m1[~bad]
m1.to_pickle(DATA / "xau_m1.pkl")
h1 = m1.resample("1h").agg({"Open": "first", "High": "max", "Low": "min", "Close": "last"}).dropna()
h1.to_pickle(DATA / "xau_h1.pkl")
print(f"M1: {len(m1):,} bars {m1.index[0]} .. {m1.index[-1]} (dropped {int(bad.sum())} bad)")
print(f"H1: {len(h1):,} bars")
gaps = m1.index.to_series().diff()
print("gaps > 3 days:", (gaps > pd.Timedelta(days=3)).sum())
