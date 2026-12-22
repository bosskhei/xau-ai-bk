#!/usr/bin/env python3
"""XAUUSD hourly signal bot.

Every hour it checks three rule-based setups on the last closed H1 candle,
looks up how that same setup performed over ~2 years of history, and sends
the best one (or "no setup") to Telegram.

Usage:
  python signal_bot.py            check now and send to Telegram
  python signal_bot.py --dry-run  check now and only print the message
  python signal_bot.py --backtest print the historical stats of every setup
  python signal_bot.py --chat-id  print your Telegram chat id (send /start to your bot first)
  python signal_bot.py --test     send a test message to Telegram

"Probability" in the message is the historical rate at which that setup hit
TP1 (or TP2) before its stop loss. It is a measured past frequency, not a
promise about the next trade.
"""
import argparse
import json
import os
import sys
from dataclasses import dataclass
from datetime import timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import requests
import yfinance as yf

HERE = Path(__file__).resolve().parent
WIB = timezone(timedelta(hours=7))

DEFAULTS = {
    "telegram_bot_token": "",
    "telegram_chat_id": "",
    "symbol": "GC=F",          # Yahoo gold futures; Yahoo has no free spot XAUUSD feed
    "price_offset": 0.0,       # add this to every price to match your broker's XAUUSD quote
    "spread": 0.30,            # round-trip cost in USD, charged on every backtest trade
    "history_days": 730,       # Yahoo serves at most ~730 days of hourly data
    "limit_valid_bars": 4,     # a limit order not filled within 4 hours is cancelled
    "max_hold_bars": 48,       # trades still open after 48 hours are closed at market
    "tp1_r": 1.5,
    "tp2_r": 2.5,
    "min_trades": 30,          # fewer historical trades than this = not enough data
    "send_when_no_setup": True,
    # high-impact news (ForexFactory calendar): "warn" = add a warning, "skip" = send no trade signal
    "news_mode": "warn",
    "news_currencies": ["USD"],
    "news_before_min": 90,     # news this many minutes after the signal counts
    "news_after_min": 30,      # ... and news this many minutes before it
    # lot calculator: lot = balance x risk% / (SL in $ x contract size)
    "account_balance": 1000,
    "risk_percent": 1.0,
    "contract_size": 100,      # oz per 1.00 lot (most brokers: 100)
}


# ---------------------------------------------------------------- config / data

def load_config():
    cfg = dict(DEFAULTS)
    # settings.json: shared settings (safe to publish); config.json: local file that may hold the token
    for name in ("settings.json", "config.json"):
        path = HERE / name
        if path.exists():
            cfg.update(json.loads(path.read_text(encoding="utf-8")))
    cfg["telegram_bot_token"] = os.environ.get("TELEGRAM_BOT_TOKEN", cfg["telegram_bot_token"]).strip()
    cfg["telegram_chat_id"] = str(os.environ.get("TELEGRAM_CHAT_ID", cfg["telegram_chat_id"])).strip()
    return cfg


def fetch(cfg):
    df = None
    for _ in range(3):  # Yahoo sometimes times out; retry a few times
        df = yf.download(cfg["symbol"], period=f'{cfg["history_days"]}d', interval="1h",
                         progress=False, auto_adjust=False, timeout=60)
        if df is not None and not df.empty:
            break
    if df is None or df.empty:
        raise RuntimeError(f'No price data from Yahoo for {cfg["symbol"]}')
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df = df[["Open", "High", "Low", "Close"]].dropna()
    df.index = pd.to_datetime(df.index, utc=True)
    now = pd.Timestamp.now(tz="UTC")
    return df[df.index + pd.Timedelta(hours=1) <= now]  # closed candles only


def live_spot():
    """Live spot XAUUSD from gold-api.com (free, no key). Returns (price, time) or (None, None)."""
    for _ in range(3):
        try:
            j = requests.get("https://api.gold-api.com/price/XAU", timeout=8,
                             headers={"User-Agent": "Mozilla/5.0"}).json()
            return float(j["price"]), pd.Timestamp(j["updatedAt"])
        except Exception:
            continue
    return None, None


NEWS_URL = "https://nfs.faireconomy.media/ff_calendar_thisweek.json"


def news_events(cfg):
    """High-impact events this week for the chosen currencies, as [(time UTC, currency, title)].
    Cached for 6 hours (the feed asks not to be polled often); stale cache is used if the feed fails."""
    cache = HERE / "data" / "news_cache.json"
    data = None
    try:
        c = json.loads(cache.read_text(encoding="utf-8"))
        if pd.Timestamp.now(tz="UTC") - pd.Timestamp(c["fetched_at"]) < pd.Timedelta(hours=6):
            data = c["events"]
    except Exception:
        c = None
    if data is None:
        try:
            r = requests.get(NEWS_URL, timeout=20, headers={"User-Agent": "Mozilla/5.0"})
            data = r.json()
            cache.write_text(json.dumps({"fetched_at": pd.Timestamp.now(tz="UTC").isoformat(),
                                         "events": data}), encoding="utf-8")
        except Exception:
            data = c["events"] if c else []
    out = []
    for e in data:
        if e.get("impact") == "High" and e.get("country") in cfg["news_currencies"]:
            try:
                out.append((pd.Timestamp(e["date"]).tz_convert("UTC"), e["country"], e["title"]))
            except Exception:
                continue
    return sorted(out)


def news_near(cfg, now):
    lo = now - pd.Timedelta(minutes=cfg["news_after_min"])
    hi = now + pd.Timedelta(minutes=cfg["news_before_min"])
    return [e for e in news_events(cfg) if lo <= e[0] <= hi]


def lot_line(cfg, sl_usd):
    risk_usd = cfg["account_balance"] * cfg["risk_percent"] / 100
    per_lot = sl_usd * cfg["contract_size"]          # $ lost per 1.00 lot if SL is hit
    lot = int(risk_usd / per_lot * 100) / 100         # round down to 0.01
    bal = f"${cfg['account_balance']:,.0f}"
    if lot < 0.01:
        real = 0.01 * per_lot
        return (f"💰 Lot: <b>0.01</b> (minimum) → risiko ${real:.2f} = "
                f"{100 * real / cfg['account_balance']:.1f}% dari modal {bal}, di atas target {cfg['risk_percent']}%")
    real = lot * per_lot
    return f"💰 Lot: <b>{lot:.2f}</b> → risiko ${real:.2f} ({100 * real / cfg['account_balance']:.1f}% dari modal {bal})"


def ema(s, n):
    return s.ewm(span=n, adjust=False).mean()


def add_indicators(df):
    d = df.copy()
    d["ema20"], d["ema50"] = ema(d.Close, 20), ema(d.Close, 50)
    tr = pd.concat([d.High - d.Low, (d.High - d.Close.shift()).abs(),
                    (d.Low - d.Close.shift()).abs()], axis=1).max(axis=1)
    d["atr"] = tr.ewm(alpha=1 / 14, adjust=False).mean()

    # H4 trend from completed 4h candles only (shift(1) avoids look-ahead)
    h4 = d.Close.resample("4h").last().dropna()
    h4_trend = np.sign(ema(h4, 50) - ema(h4, 200)).shift(1)
    d["h4_trend"] = h4_trend.reindex(d.index, method="ffill")

    # previous trading day's high / low (liquidity levels)
    day = d.index.floor("D")
    daily = d.groupby(day).agg(H=("High", "max"), L=("Low", "min")).shift(1)
    d["pdh"] = daily.H.reindex(day).to_numpy()
    d["pdl"] = daily.L.reindex(day).to_numpy()

    # recent structure for break-of-structure (BOS)
    d["hh10"] = d.High.shift(1).rolling(10).max()
    d["ll10"] = d.Low.shift(1).rolling(10).min()
    return d.iloc[200:]  # let the EMAs settle


# ---------------------------------------------------------------- setups

@dataclass
class Signal:
    setup: str
    side: int      # 1 = buy, -1 = sell
    entry: float
    sl: float
    kind: str      # "limit" or "market"
    zone: str


def detect(a, i):
    """Setups that trigger on the close of candle i. `a` is a dict of numpy arrays."""
    out = []
    atr, trend, close = a["atr"][i], a["h4_trend"][i], a["Close"][i]
    if not (np.isfinite(atr) and np.isfinite(trend)) or atr <= 0:
        return out
    for side in (1, -1):
        word = "naik" if side == 1 else "turun"

        # 1. Trend pullback: H4 trend + price above/below EMA50, buy limit at EMA20
        dist = (close - a["ema20"][i]) * side
        if trend == side and (close - a["ema50"][i]) * side > 0 and 0 < dist < atr:
            e = a["ema20"][i]
            out.append(Signal("Trend Pullback", side, e, e - side * 1.2 * atr, "limit",
                              f"EMA20 H1, tren H4 {word}"))

        # 2. Order block: break of 10-candle structure in trend direction,
        #    limit at the last opposite candle before the break
        broke = close > a["hh10"][i] if side == 1 else close < a["ll10"][i]
        if trend == side and broke:
            for j in range(i - 1, max(i - 7, -1), -1):
                bearish = a["Close"][j] < a["Open"][j]
                if (side == 1 and bearish) or (side == -1 and not bearish and a["Close"][j] != a["Open"][j]):
                    e = a["High"][j] if side == 1 else a["Low"][j]
                    sl = a["Low"][j] - 0.25 * atr if side == 1 else a["High"][j] + 0.25 * atr
                    if (close - e) * side > 0 and 0.5 * atr <= abs(e - sl) <= 2.5 * atr:
                        out.append(Signal("Order Block", side, e, sl, "limit",
                                          f"Order Block setelah BOS, tren H4 {word}"))
                    break

        # 3. Liquidity sweep: wick through previous day's low/high, close back inside
        lvl = a["pdl"][i] if side == 1 else a["pdh"][i]
        if np.isfinite(lvl):
            lo, hi = a["Low"][i], a["High"][i]
            swept = lo < lvl < close if side == 1 else hi > lvl > close
            if swept:
                sl = lo - 0.25 * atr if side == 1 else hi + 0.25 * atr
                if 0.3 * atr <= abs(close - sl) <= 3 * atr:
                    out.append(Signal("Liquidity Sweep", side, close, sl, "market",
                                      "Sweep low kemarin" if side == 1 else "Sweep high kemarin"))
    return out


def targets(sig, cfg):
    r = abs(sig.entry - sig.sl)
    return sig.entry + sig.side * cfg["tp1_r"] * r, sig.entry + sig.side * cfg["tp2_r"] * r


def simulate(sig, i, a, cfg):
    """Replay one signal on later candles. Plan: half closed at TP1, then the stop
    moves to entry, the other half runs to TP2. When a candle touches both the
    stop and a target, the stop is assumed to come first (conservative)."""
    H, L, C = a["High"], a["Low"], a["Close"]
    n, side, e, sl = len(C), sig.side, sig.entry, sig.sl
    risk = abs(e - sl)
    tp1, tp2 = targets(sig, cfg)
    r1, r2 = cfg["tp1_r"], cfg["tp2_r"]
    cost = cfg["spread"] / risk
    reached = (lambda k, p: H[k] >= p) if side == 1 else (lambda k, p: L[k] <= p)
    stopped = (lambda k, p: L[k] <= p) if side == 1 else (lambda k, p: H[k] >= p)

    if sig.kind == "market":
        start = i + 1
    else:
        fill = None
        for k in range(i + 1, min(i + 1 + cfg["limit_valid_bars"], n)):
            if stopped(k, e):          # price came back to the limit
                fill = k
                break
            if reached(k, tp1):        # ran away without us
                return None
        if fill is None:
            return None
        if stopped(fill, sl):
            return {"tp1": False, "tp2": False, "r": -1 - cost}
        start = fill + 1

    hit1, stop = False, sl
    last = min(start + cfg["max_hold_bars"], n)
    for k in range(start, last):
        if stopped(k, stop):
            return {"tp1": hit1, "tp2": False, "r": (0.5 * r1 if hit1 else -1) - cost}
        if not hit1 and reached(k, tp1):
            hit1, stop = True, e
        if hit1 and reached(k, tp2):
            return {"tp1": True, "tp2": True, "r": 0.5 * r1 + 0.5 * r2 - cost}
    if start + cfg["max_hold_bars"] > n:
        return None  # trade not finished yet: leave it out of the stats
    rest = (C[last - 1] - e) * side / risk
    return {"tp1": hit1, "tp2": False, "r": (0.5 * r1 + 0.5 * rest if hit1 else rest) - cost}


# ---------------------------------------------------------------- backtest

def fresh_signals(a, i, cfg):
    """Setups on candle i, minus repeats of a setup that already fired in the
    previous few candles (one idea = one signal, so the stats aren't inflated)."""
    recent = {(s.setup, s.side) for j in range(max(i - cfg["limit_valid_bars"] + 1, 0), i)
              for s in detect(a, j)}
    return [s for s in detect(a, i) if (s.setup, s.side) not in recent]


def backtest(d, cfg):
    a = {c: d[c].to_numpy(dtype=float) for c in d.columns}
    rows = []
    for i in range(len(d) - 1):
        for sig in fresh_signals(a, i, cfg):
            res = simulate(sig, i, a, cfg)
            if res:
                rows.append({"time": d.index[i], "setup": sig.setup, "side": sig.side, **res})
    return pd.DataFrame(rows)


def stats(trades, setup, side, cfg):
    t = trades[(trades.setup == setup) & (trades.side == side)] if len(trades) else trades
    n = len(t)
    if n == 0:
        return {"n": 0, "p1": 0.0, "p2": 0.0, "exp": 0.0, "pf": 0.0}
    win, loss = t.r[t.r > 0].sum(), -t.r[t.r < 0].sum()
    return {"n": n, "p1": t.tp1.mean() * 100, "p2": t.tp2.mean() * 100,
            "exp": t.r.mean(), "pf": win / loss if loss else float("inf")}


def strength(st, cfg):
    if st["n"] < cfg["min_trades"]:
        return "DATA KURANG", "❔"
    # graded on average result per trade after spread, since that is what
    # decides whether a setup made money, not the hit rate alone
    if st["exp"] <= 0:
        return "NEGATIF", "⛔"
    if st["exp"] >= 0.15 and st["n"] >= 100:
        return "STRONG", "🔥"
    if st["exp"] >= 0.05:
        return "MEDIUM", "⭐"
    return "WEAK", "⚠️"


# ---------------------------------------------------------------- message

def pips(x):
    return int(round(abs(x) * 10))  # gold: 1 pip = 0.10 USD


def fmt(p, cfg):
    return f'{p + cfg["price_offset"]:.2f}'


def build_message(d, trades, cfg):
    a = {c: d[c].to_numpy(dtype=float) for c in d.columns}
    i = len(d) - 1
    bar_close = (d.index[i] + pd.Timedelta(hours=1)).tz_convert(WIB)
    when = bar_close.strftime("%d-%m-%Y %H:%M WIB")
    price, trend, atr = a["Close"][i], a["h4_trend"][i], a["atr"][i]
    trend_txt = "NAIK" if trend > 0 else "TURUN" if trend < 0 else "DATAR"

    candidates = []
    for sig in fresh_signals(a, i, cfg):
        st = stats(trades, sig.setup, sig.side, cfg)
        candidates.append((sig, st, strength(st, cfg)))
    tradable = [c for c in candidates if c[2][0] in ("STRONG", "MEDIUM", "WEAK")]

    line = "━━━━━━━━━━━━━━━━━━"
    if not tradable:
        if not cfg["send_when_no_setup"]:
            return None
        why = "Tidak ada setup yang muncul di candle H1 terakhir."
        if candidates:
            names = ", ".join(f'{c[0].setup} {"BUY" if c[0].side == 1 else "SELL"} ({c[2][0].lower()})'
                              for c in candidates)
            why = f"Setup muncul tapi hasil historisnya tidak layak: {names}."
        return (f"⏸ <b>XAUUSD: TIDAK ADA SINYAL</b>\n{line}\n"
                f"🕐 <b>{when}</b>\n"
                f"💲 Harga: {fmt(price, cfg)}\n"
                f"📈 Tren H4: {trend_txt} | ATR H1: {atr:.2f}\n\n"
                f"{why}\nTunggu update jam berikutnya.\n{line}\n"
                f"🤖 XAU Signal Bot")

    sig, st, (label, icon) = max(tradable, key=lambda c: c[1]["exp"])
    tp1, tp2 = targets(sig, cfg)
    buy = sig.side == 1
    order = ("BUY" if buy else "SELL") + (" LIMIT" if sig.kind == "limit" else " NOW")
    entry_line = (f"🎯 {order}: {fmt(sig.entry, cfg)} (market: {fmt(price, cfg)})"
                  if sig.kind == "limit" else f"🎯 {order} @ {fmt(sig.entry, cfg)}")
    others = [c for c in tradable if c[0] is not sig]
    extra = ""
    if others:
        extra = "\n🔎 Setup lain: " + ", ".join(
            f'{c[0].setup} {"BUY" if c[0].side == 1 else "SELL"} ({c[1]["p1"]:.0f}%)' for c in others)
    valid = f'\n⏳ Limit berlaku {cfg["limit_valid_bars"]} jam' if sig.kind == "limit" else ""

    return (f"🚨 <b>XAU SIGNAL BOT</b>\n{line}\n"
            f"{'🟢' if buy else '🔴'} <b>{'BUY' if buy else 'SELL'} XAUUSD</b>\n"
            f"🕐 <b>{when}</b>\n"
            f"🧠 Strategi: <b>{sig.setup}</b> ({sig.zone})\n"
            f"🏆 Peluang TP1: <b>{st['p1']:.0f}%</b> | TP2: <b>{st['p2']:.0f}%</b>\n"
            f"{icon} <i>{label}</i>\n\n"
            f"{entry_line}{valid}\n\n"
            f"🛑 SL  : {fmt(sig.sl, cfg)} (-{pips(sig.entry - sig.sl)} pip)\n"
            f"✅ TP1 : {fmt(tp1, cfg)} (+{pips(tp1 - sig.entry)} pip)\n"
            f"🏆 TP2 : {fmt(tp2, cfg)} (+{pips(tp2 - sig.entry)} pip)\n"
            f"📐 RR  : TP1 1:{cfg['tp1_r']:.2f} | TP2 1:{cfg['tp2_r']:.2f}\n"
            f"💡 Kelola: tutup 50% di TP1, geser SL ke entry\n\n"
            f"📊 Backtest {cfg['history_days'] // 365} thn setup ini: {st['n']} trade, "
            f"rata-rata {st['exp']:+.2f}R/trade, PF {st['pf']:.2f}{extra}\n{line}\n"
            f"⚠️ Bukan saran keuangan. Peluang = frekuensi historis, bukan jaminan.")


# ---------------------------------------------------------------- telegram

def telegram(cfg, method, **params):
    token = cfg["telegram_bot_token"]
    if not token:
        sys.exit("telegram_bot_token belum diisi di config.json")
    try:
        r = requests.post(f"https://api.telegram.org/bot{token}/{method}", data=params, timeout=30)
        body = r.json()
    except Exception as exc:  # never print the URL: it contains the token
        sys.exit(f"Gagal menghubungi Telegram: {type(exc).__name__}")
    if not body.get("ok"):
        sys.exit(f"Telegram menolak: {body.get('description', 'unknown error')}")
    return body["result"]


def find_chat_id(cfg):
    """If exactly one person has messaged the bot privately, use and save their chat id."""
    updates = telegram(cfg, "getUpdates")
    chats = {u["message"]["chat"]["id"] for u in updates
             if "message" in u and u["message"]["chat"].get("type") == "private"}
    if len(chats) != 1:
        return ""
    cid = str(chats.pop())
    path = HERE / "config.json"
    saved = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    saved["telegram_chat_id"] = cid
    path.write_text(json.dumps(saved, indent=2), encoding="utf-8")
    return cid


def send(cfg, text, **extra):
    if not cfg["telegram_chat_id"]:
        cfg["telegram_chat_id"] = find_chat_id(cfg)
    if not cfg["telegram_chat_id"]:
        sys.exit("telegram_chat_id belum ada: buka bot Anda di Telegram dan klik Start dulu.")
    return telegram(cfg, "sendMessage", chat_id=cfg["telegram_chat_id"], text=text,
                    parse_mode="HTML", disable_web_page_preview="true", **extra)


# ---------------------------------------------------------------- copy of the group's rule

def build_replica_message(df, cfg):
    """Copy of the "SIGNAL AI TRADING SYSTEM" rule, decoded from 1,400 of their signals:
    SELL if the last H1 candle fell more than $3.45 and price is below 4 hours ago, else BUY;
    limit $2 better than market (1 hour), SL $4, TP1 1.1R, TP2 1.9R.
    The probability shown is this rule's measured history (analysis/replica_stats.py),
    not a made-up number."""
    o, c = float(df.Open.iloc[-1]), float(df.Close.iloc[-1])
    body, ret4 = c - o, c - float(df.Close.iloc[-5])
    side = -1 if (body < -3.45 and ret4 < 0) else 1
    buy = side == 1
    market = cfg["_spot"] if cfg.get("_spot") else c + cfg["price_offset"]
    entry = market - side * 2.0
    sl, tp1, tp2 = entry - side * 4.0, entry + side * 4.4, entry + side * 7.6
    st_path = HERE / "data" / "replica_stats.json"
    all_st = json.loads(st_path.read_text(encoding="utf-8"))
    st = all_st["last_12m"]["BUY" if buy else "SELL"]
    bt = all_st["all_since_2019"]["BUY" if buy else "SELL"]
    why = (f"candle 1 jam terakhir {'naik' if body >= 0 else 'turun'} ${abs(body):.1f}, "
           f"harga {'naik' if ret4 >= 0 else 'turun'} ${abs(ret4):.1f} dari 4 jam lalu")
    when = (df.index[-1] + pd.Timedelta(hours=1)).tz_convert(WIB).strftime("%d-%m-%Y %H:%M WIB")
    now = pd.Timestamp.now(tz="UTC")
    news = news_near(cfg, now)
    news_txt = ""
    if news:
        items = "\n".join(f"   • {c} {t} — {ts.tz_convert(WIB):%H:%M} WIB "
                          f"({'dalam ' + str(int((ts - now).total_seconds() // 60)) + ' menit' if ts > now else 'baru saja'})"
                          for ts, c, t in news)
        news_txt = f"⚠️ <b>BERITA BESAR</b>\n{items}\n   Harga bisa gerak liar, SL $4 gampang kena.\n\n"
        if cfg["news_mode"] == "skip":
            when_s = (df.index[-1] + pd.Timedelta(hours=1)).tz_convert(WIB).strftime("%d-%m-%Y %H:%M WIB")
            return (f"🚨 <b>XAU AI BK</b>\n⏸️ <b>Sinyal {when_s} dilewati</b>\n\n{news_txt}"
                    f"Sinyal berikutnya jalan normal setelah berita lewat.")
    cfg["_signal"] = {"side": "BUY" if buy else "SELL", "entry": round(entry, 1), "sl": round(sl, 1),
                      "tp1": round(tp1, 1), "tp2": round(tp2, 1), "candle": str(df.index[-1])}
    line = "━━━━━━━━━━━━━━━━━━"
    p = lambda x: f"{x:.1f}"
    src = f" spot {cfg['_spot_time'].tz_convert(WIB):%H:%M} WIB" if cfg.get("_spot") else ""
    return (f"🚨 <b>XAU AI BK</b>\n{line}\n"
            f"{'🟢' if buy else '🔴'} <b>{'BUY' if buy else 'SELL'} XAUUSD</b>\n"
            f"🕐 <b>{when}</b>\n"
            f"\n"
            f"{news_txt}"
            f"🎯 {'BUY' if buy else 'SELL'} LIMIT: {p(entry)} (market: {p(market)}{src}) — {why}\n"
            f"⏳ Limit berlaku 1 jam\n\n"
            f"🛑 SL  : {p(sl)} (-40 pip)\n"
            f"✅ TP1 : {p(tp1)} (+44 pip)\n"
            f"🏆 TP2 : {p(tp2)} (+76 pip)\n"
            f"📐 RR  : TP1 1:1.10 | TP2 1:1.90\n"
            f"{lot_line(cfg, 4.0)}\n\n"
            f"📊 Backtest 7 thn setup ini: {bt['trades']:,} trade, rata-rata {bt['avg_r']:+.2f}R/trade, "
            f"PF {bt['pf']:.2f}\n{line}\n"
            f"⚠️ Bukan saran keuangan.")


def fetch_with_spot(cfg):
    """Latest H1 candles plus the live spot price (stored in cfg for the message)."""
    raw = fetch(cfg)
    spot, spot_t = live_spot()
    if spot:  # use the live spot price; the futures-spot gap changes, so no fixed offset
        cfg["_spot"], cfg["_spot_time"] = spot, spot_t
        cfg["price_offset"] = spot - float(raw.Close.iloc[-1])
    else:
        print("Harga spot live gagal diambil, pakai GC=F + price_offset.")
    return raw


def journal_signal(cfg, res, **extra):
    """Append the sent signal to the journal so tracker.py follows it and reports results."""
    if not cfg.get("_signal"):
        return
    journal = HERE / "data" / "journal"
    journal.mkdir(parents=True, exist_ok=True)
    rec = dict(cfg["_signal"], id=pd.Timestamp.now(tz="UTC").isoformat(timespec="seconds"),
               message_id=res.get("message_id") if isinstance(res, dict) else None, **extra)
    with open(journal / "signals.jsonl", "a", encoding="utf-8") as fh:
        fh.write(json.dumps(rec) + "\n")


def signal_on_demand(cfg, reply_to=None):
    """/sinyal: send a signal from the latest candle right now and journal it.
    cfg is changed (spot price, _signal), so pass a copy. Returns a short log line."""
    raw = fetch_with_spot(cfg)
    extra = {"reply_to_message_id": reply_to, "allow_sending_without_reply": "true"} if reply_to else {}
    if pd.Timestamp.now(tz="UTC") - (raw.index[-1] + pd.Timedelta(hours=1)) > pd.Timedelta(minutes=90):
        send(cfg, "⏸️ Pasar gold lagi tutup (atau data belum update), jadi belum ada sinyal baru.", **extra)
        return "pasar tutup"
    res = send(cfg, build_replica_message(raw, cfg), **extra)
    journal_signal(cfg, res, manual=True)
    return f"sinyal manual candle {raw.index[-1]}"


# ---------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--backtest", action="store_true")
    ap.add_argument("--chat-id", action="store_true")
    ap.add_argument("--test", action="store_true")
    ap.add_argument("--force", action="store_true", help="send even if this candle was already sent")
    args = ap.parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")  # Windows console: allow emoji
    cfg = load_config()

    if args.chat_id:
        updates = telegram(cfg, "getUpdates")
        chats = {u["message"]["chat"]["id"]: u["message"]["chat"].get("first_name") or
                 u["message"]["chat"].get("title") for u in updates if "message" in u}
        if not chats:
            sys.exit("Belum ada pesan. Buka bot Anda di Telegram, kirim /start, lalu jalankan lagi.")
        for cid, name in chats.items():
            print(f"chat_id {cid}  ({name})")
        return
    if args.test:
        send(cfg, "✅ XAU Signal Bot terhubung. Sinyal akan dikirim tiap jam.")
        print("Pesan tes terkirim.")
        return

    raw = fetch_with_spot(cfg)
    if cfg.get("mode") == "smc_replica" and not args.backtest:
        d, msg = raw, build_replica_message(raw, cfg)
    else:
        d = add_indicators(raw)
        trades = backtest(d, cfg)
        msg = None

    if args.backtest:
        print(f'Data: {cfg["symbol"]} H1 {d.index[0]:%Y-%m-%d} .. {d.index[-1]:%Y-%m-%d}, '
              f'spread {cfg["spread"]} USD, TP1 {cfg["tp1_r"]}R, TP2 {cfg["tp2_r"]}R\n')
        print(f'{"setup":<16}{"side":<6}{"trades":>7}{"TP1%":>7}{"TP2%":>7}{"avg R":>8}{"PF":>6}')
        for setup in ("Trend Pullback", "Order Block", "Liquidity Sweep"):
            for side in (1, -1):
                st = stats(trades, setup, side, cfg)
                print(f'{setup:<16}{"BUY" if side == 1 else "SELL":<6}{st["n"]:>7}{st["p1"]:>7.1f}'
                      f'{st["p2"]:>7.1f}{st["exp"]:>+8.3f}{st["pf"]:>6.2f}')
        return

    last_close = d.index[-1] + pd.Timedelta(hours=1)
    if pd.Timestamp.now(tz="UTC") - last_close > pd.Timedelta(minutes=90) and not args.force:
        print("Pasar tutup / data belum update. Tidak ada pesan dikirim.")
        return

    if msg is None:
        msg = build_message(d, trades, cfg)
    if msg is None:
        print("Tidak ada setup (send_when_no_setup = false).")
        return
    if args.dry_run:
        print(msg)
        return

    state_path = HERE / "state.json"
    key = str(d.index[-1])
    state = json.loads(state_path.read_text()) if state_path.exists() else {}
    if state.get("last_bar") == key and not args.force:
        print("Candle ini sudah dikirim.")
        return
    res = send(cfg, msg)
    state_path.write_text(json.dumps({"last_bar": key}))
    journal_signal(cfg, res)
    print("Terkirim:", key)


if __name__ == "__main__":
    main()
