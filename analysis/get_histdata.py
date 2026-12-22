"""Download free XAUUSD 1-minute bars from HistData.com into data/histdata/.

Usage: python get_histdata.py 2020 2021 ... 2026
Full past years come as one zip; the current year comes month by month.
HistData timestamps are EST without daylight saving (UTC-5 all year).
"""
import re
import sys
import time
from datetime import date
from pathlib import Path

import requests

OUT = Path(__file__).resolve().parent.parent / "data" / "histdata"
OUT.mkdir(parents=True, exist_ok=True)
BASE = "https://www.histdata.com"
S = requests.Session()
S.headers["User-Agent"] = "Mozilla/5.0"


def fetch(year, month=None):
    name = f"XAUUSD_M1_{year}" + (f"{month:02d}" if month else "") + ".zip"
    dest = OUT / name
    if dest.exists() and dest.stat().st_size > 10_000:
        print("have", name)
        return True
    page = f"{BASE}/download-free-forex-historical-data/?/ascii/1-minute-bar-quotes/xauusd/{year}" + (f"/{month}" if month else "")
    html = S.get(page, timeout=60).text
    tk = re.search(r'name="tk" id="tk" value="([0-9a-f]+)"', html)
    if not tk:
        print("not available:", name)
        return False
    form = {"tk": tk.group(1), "date": str(year), "datemonth": f"{year}{month:02d}" if month else str(year),
            "platform": "ASCII", "timeframe": "M1", "fxpair": "XAUUSD"}
    r = S.post(f"{BASE}/get.php", data=form, headers={"Referer": page}, timeout=300)
    if r.status_code != 200 or r.content[:2] != b"PK":
        print("failed:", name, r.status_code, len(r.content))
        return False
    dest.write_bytes(r.content)
    print("saved", name, f"{len(r.content) / 1e6:.1f} MB")
    return True


for y in map(int, sys.argv[1:]):
    if y < date.today().year:
        fetch(y)
    else:
        for m in range(1, 13):
            if not fetch(y, m):
                break
            time.sleep(1)
    time.sleep(1)
