#!/usr/bin/env python3
"""Follow every signal the bot sent and report what happened.

Runs every 5 minutes (Task Scheduler). Each run polls the live spot price
(gold-api.com) every 10 seconds for almost 5 minutes and updates each trade:

  pending  limit waiting (valid 1 hour after the signal)  -> filled / expired
  open     filled, before TP1                             -> TP1 (half closed, SL to entry) / SL
  runner   after TP1                                      -> TP2 / back to entry
  any open trade is closed at the current price 24 hours after the fill

Telegram notifications reply to the original signal. A daily recap is sent at
rekap_hour_wib (default 23:00 WIB) on days that had signals.

Results in R: SL = -1R, TP1 half = +0.55R, TP2 total = +1.5R, entry after TP1 = +0.55R.
SL is $4, so 1R is about $4 per 0.01 lot. The recap also shows results after a $0.30 spread.
The price is only checked while this PC is on: moves while it sleeps are judged
from the price when it wakes up.

While it runs it also answers Telegram commands from the configured chat:
  /sinyal  a signal from the latest candle right now (journaled and tracked)
  /rekap   today's recap

  python tracker.py           normal run (scheduled)
  python tracker.py --rekap   send today's recap now
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import pandas as pd

from signal_bot import HERE, WIB, live_spot, load_config, news_events, send, signal_on_demand, telegram

JOURNAL = HERE / "data" / "journal"
SIGNALS = JOURNAL / "signals.jsonl"
TRADES = JOURNAL / "trades.json"
STATE = JOURNAL / "tracker_state.json"
RUN_SECONDS, POLL_SECONDS = 285, 10
LIMIT_VALID, MAX_HOLD = pd.Timedelta(hours=1), pd.Timedelta(hours=24)
SPREAD_R = 0.30 / 4.0
LOT_USD_PER_R = 4.0  # 0.01 lot = 1 oz; SL $4 -> $4 per R


def load_json(path, default):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError):
        return default


def save_json(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=1), encoding="utf-8")
    os.replace(tmp, path)


def sync_new_signals(trades):
    if not SIGNALS.exists():
        return
    for line in SIGNALS.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        s = json.loads(line)
        if s["id"] not in trades:
            trades[s["id"]] = dict(s, state="pending")


def fmt_wib(ts):
    return pd.Timestamp(ts).tz_convert(WIB).strftime("%H:%M WIB")


def result_line(r):
    return f"Hasil: <b>{r:+.2f}R</b> (≈ {r * LOT_USD_PER_R:+.1f}$ per 0.01 lot)"


def step(t, price, now):
    """Advance one trade with the latest price. Returns notification text or None."""
    if t["state"] == "closed":
        return None
    sgn = 1 if t["side"] == "BUY" else -1
    e = t["entry"]
    move = sgn * (price - e)
    pip = lambda x: f"{x * 10:+.0f} pip"
    head = f"{t['side']} {e:.1f}"
    if t["state"] == "pending":
        if now - pd.Timestamp(t["id"]) > LIMIT_VALID:
            t.update(state="closed", reason="expired", closed_at=now.isoformat(), r=None)
            return ("expired", None)
        if move <= 0:
            t.update(state="open", filled_at=now.isoformat(), fill_price=price)
            return ("fill", f"📥 <b>ORDER TER-FILL</b> {t['side']} LIMIT {e:.1f} ({fmt_wib(now)})")
        return None
    risk, d1, d2 = abs(e - t["sl"]), abs(t["tp1"] - e), abs(t["tp2"] - e)
    held = now - pd.Timestamp(t["filled_at"])
    if t["state"] == "open":
        if move <= -risk:
            t.update(state="closed", reason="sl", closed_at=now.isoformat(), exit=price, r=-1.0)
            return ("sl", f"❌ <b>SL HIT</b> {head} → {t['sl']:.1f} ({pip(-risk)})\n{result_line(-1.0)}")
        if move >= d1:
            t.update(state="runner", tp1_at=now.isoformat())
            if move >= d2:
                r = 0.5 * d1 / risk + 0.5 * d2 / risk
                t.update(state="closed", reason="tp2", closed_at=now.isoformat(), exit=price, r=r)
                return ("tp2", f"🏆 <b>TP1 + TP2 HIT</b> {head} → {t['tp2']:.1f} ({pip(d2)})\n{result_line(r)}")
            return ("tp1", f"✅ <b>TP1 HIT</b> {head} → {t['tp1']:.1f} ({pip(d1)})\n"
                           f"Setengah posisi close, SL geser ke entry {e:.1f}")
        if held > MAX_HOLD:
            r = move / risk
            t.update(state="closed", reason="timeout", closed_at=now.isoformat(), exit=price, r=r)
            return ("timeout", f"⌛ <b>DITUTUP 24 JAM</b> {head} → {price:.1f} ({pip(move)})\n{result_line(r)}")
        return None
    if t["state"] == "runner":
        half = 0.5 * d1 / risk
        if move >= d2:
            r = half + 0.5 * d2 / risk
            t.update(state="closed", reason="tp2", closed_at=now.isoformat(), exit=price, r=r)
            return ("tp2", f"🏆 <b>TP2 HIT</b> {head} → {t['tp2']:.1f} ({pip(d2)})\n{result_line(r)}")
        if move <= 0:
            t.update(state="closed", reason="be", closed_at=now.isoformat(), exit=e, r=half)
            return ("be", f"➖ <b>BALIK KE ENTRY</b> {head} setelah TP1\n{result_line(half)}")
        if held > MAX_HOLD:
            r = half + 0.5 * move / risk
            t.update(state="closed", reason="timeout", closed_at=now.isoformat(), exit=price, r=r)
            return ("timeout", f"⌛ <b>DITUTUP 24 JAM</b> {head} → {price:.1f} (sisa posisi)\n{result_line(r)}")
    return None


def summary(ts):
    filled = [t for t in ts if t.get("filled_at")]
    closed = [t for t in filled if t["state"] == "closed"]
    r = [t["r"] for t in closed]
    tp1 = sum(1 for t in filled if t.get("tp1_at"))
    reasons = lambda k: sum(1 for t in closed if t["reason"] == k)
    return dict(signals=len(ts), filled=len(filled), closed=len(closed), running=len(filled) - len(closed),
                tp1=tp1, tp2=reasons("tp2"), sl=reasons("sl"), be=reasons("be"), timeout=reasons("timeout"),
                win=100 * sum(1 for x in r if x > 0) / len(r) if r else None,
                R=sum(r), R_net=sum(r) - SPREAD_R * len(r))


def rekap_text(trades, day):
    """day: a date in WIB. Today's numbers are signals sent that day."""
    allt = list(trades.values())
    today = [t for t in allt if pd.Timestamp(t["id"]).tz_convert(WIB).date() == day]
    a, b = summary(today), summary(allt)
    since = min(pd.Timestamp(t["id"]) for t in allt).tz_convert(WIB).strftime("%d-%m-%Y")
    win = lambda s: f"{s['win']:.0f}%" if s["win"] is not None else "-"
    usd = lambda x: f"{x * LOT_USD_PER_R:+.1f}$"
    line = "━━━━━━━━━━━━━━━━━━"
    return (f"📒 <b>REKAP XAU AI BK — {day:%d-%m-%Y}</b>\n{line}\n"
            f"Sinyal: {a['signals']} | ter-fill: {a['filled']} | masih jalan: {a['running']}\n"
            f"✅ TP1: {a['tp1']} | 🏆 TP2: {a['tp2']} | ➖ BE: {a['be']} | ❌ SL: {a['sl']} | ⌛ 24 jam: {a['timeout']}\n"
            f"Winrate (yang sudah selesai): <b>{win(a)}</b>\n"
            f"Total: <b>{a['R']:+.2f}R</b> ({usd(a['R'])} per 0.01 lot) | setelah spread: {a['R_net']:+.2f}R\n\n"
            f"📈 <b>Sejak {since}</b>: {b['signals']} sinyal, {b['closed']} selesai, winrate {win(b)}\n"
            f"Total: <b>{b['R']:+.2f}R</b> ({usd(b['R'])} per 0.01 lot) | setelah spread: {b['R_net']:+.2f}R\n{line}")


def notify(cfg, trade, text):
    try:
        extra = {}
        if trade.get("message_id"):
            extra = {"reply_to_message_id": trade["message_id"], "allow_sending_without_reply": "true"}
        send(cfg, text, **extra)
    except SystemExit as exc:  # a failed message must not stop the tracking loop
        print("Notifikasi gagal:", exc)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rekap", action="store_true", help="send today's recap now")
    args = ap.parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    cfg = load_config()
    JOURNAL.mkdir(parents=True, exist_ok=True)
    trades = load_json(TRADES, {})
    sync_new_signals(trades)
    save_json(TRADES, trades)

    if args.rekap:
        if not trades:
            print("Belum ada sinyal tercatat.")
            return
        send(cfg, rekap_text(trades, pd.Timestamp.now(tz=WIB).date()))
        print("Rekap terkirim.")
        return

    lock = JOURNAL / "tracker.lock"  # never run two loops at once
    if not os.environ.get("TRACK_UNTIL_MINUTE") and lock.exists() and \
            time.time() - lock.stat().st_mtime < RUN_SECONDS + 60:
        print("Tracker lain masih jalan.")
        return
    lock.write_text(str(os.getpid()))
    try:
        loop(cfg, trades)
    finally:
        lock.unlink(missing_ok=True)


def news_alert(cfg, trades):
    """Warn once, about 30 minutes before each high-impact event."""
    now = pd.Timestamp.now(tz="UTC")
    soon = [e for e in news_events(cfg) if now < e[0] <= now + pd.Timedelta(minutes=30)]
    st = load_json(STATE, {})
    done = set(st.get("news_alerted", []))
    new = [e for e in soon if f"{e[0].isoformat()} {e[2]}" not in done]
    if not new:
        return
    running = sum(1 for t in trades.values() if t["state"] in ("open", "runner"))
    pending = sum(1 for t in trades.values() if t["state"] == "pending")
    items = "\n".join(f"• {c} {t} — <b>{ts.tz_convert(WIB):%H:%M} WIB</b>" for ts, c, t in new)
    notify(cfg, {}, f"⚠️ <b>BERITA BESAR {int((new[0][0] - now).total_seconds() // 60)} MENIT LAGI</b>\n{items}\n\n"
                    f"Gold bisa gerak $20–50 dalam hitungan menit. Trade jalan: {running}, limit menunggu: {pending}.\n"
                    f"Pertimbangkan tutup/geser SL atau batalkan limit sebelum rilis.")
    done |= {f"{e[0].isoformat()} {e[2]}" for e in new}
    save_json(STATE, dict(load_json(STATE, {}), news_alerted=sorted(done)[-50:]))
    print("Peringatan berita terkirim:", [e[2] for e in new])


HELP = ("🤖 <b>XAU AI BK</b> — perintah:\n"
        "/sinyal — minta sinyal sekarang (dari candle 1 jam terakhir)\n"
        "/rekap — hasil hari ini dan sejak awal\n\n"
        "Sinyal otomatis tetap dikirim tiap jam. Perintah dijawab dalam ±10 detik, "
        "kadang sampai beberapa menit di sekitar pergantian jam.")
COMMANDS = [{"command": "sinyal", "description": "Minta sinyal XAUUSD sekarang"},
            {"command": "rekap", "description": "Hasil hari ini dan sejak awal"}]


def handle_commands(cfg, trades):
    """Answer /sinyal, /rekap and /help sent to the bot from the configured chat only."""
    st = load_json(STATE, {})
    try:
        if st.get("commands_set") != 1:  # shows the commands in Telegram's menu button
            telegram(cfg, "setMyCommands", commands=json.dumps(COMMANDS))
            st = dict(load_json(STATE, {}), commands_set=1)
            save_json(STATE, st)
        updates = telegram(cfg, "getUpdates", offset=st.get("tg_offset", 0), timeout=0,
                           allowed_updates=json.dumps(["message"]))
    except SystemExit as exc:  # telegram() exits on errors; never stop the tracking loop for it
        print("Cek perintah gagal:", exc)
        return
    if not updates:
        return
    # confirm them first, so a crash below never answers the same command twice
    save_json(STATE, dict(load_json(STATE, {}), tg_offset=updates[-1]["update_id"] + 1))
    for u in updates:
        m = u.get("message") or {}
        text = (m.get("text") or "").strip()
        if str(m.get("chat", {}).get("id")) != str(cfg["telegram_chat_id"]) or not text.startswith("/"):
            continue
        cmd = text.split()[0].split("@")[0].lower()
        reply = {"reply_to_message_id": m["message_id"], "allow_sending_without_reply": "true"}
        try:
            if cmd in ("/sinyal", "/signal"):
                print("Perintah /sinyal:", signal_on_demand(dict(cfg), reply_to=m["message_id"]))
                sync_new_signals(trades)
                save_json(TRADES, trades)
            elif cmd == "/rekap":
                today = pd.Timestamp.now(tz=WIB).date()
                send(cfg, rekap_text(trades, today) if trades else "Belum ada sinyal tercatat.", **reply)
                print("Perintah /rekap dijawab.")
            else:
                send(cfg, HELP, **reply)
        except SystemExit as exc:
            print(f"Perintah {cmd} gagal:", exc)
        except Exception as exc:  # e.g. Yahoo down: tell the user instead of staying silent
            print(f"Perintah {cmd} error: {type(exc).__name__}: {exc}")
            try:
                send(cfg, "⚠️ Gagal ambil data harga, coba lagi sebentar.", **reply)
            except SystemExit:
                pass


def loop(cfg, trades):
    notify_fill = cfg.get("notify_fill", False)
    rekap_hour = int(cfg.get("rekap_hour_wib", 23))
    t_end = time.time() + RUN_SECONDS
    until = os.environ.get("TRACK_UNTIL_MINUTE")
    if until:  # GitHub Actions: one job per hour keeps watching until minute XX of this hour
        now = pd.Timestamp.now(tz="UTC")
        stop = now.floor("h") + pd.Timedelta(minutes=int(until))
        if stop <= now:
            stop += pd.Timedelta(hours=1)
        t_end = stop.timestamp()
    polls = fails = 0
    while True:
        if cfg.get("news_alert", True):
            news_alert(cfg, trades)
        if cfg.get("telegram_commands", True):
            handle_commands(cfg, trades)
        sync_new_signals(trades)
        active = [t for t in trades.values() if t["state"] != "closed"]
        if active:
            price, _ = live_spot()
            polls += 1
            fails += price is None
            if price is not None:
                now = pd.Timestamp.now(tz="UTC")
                events = [(t, step(t, price, now)) for t in active]
                save_json(TRADES, trades)
                for t, ev in events:
                    if not ev:
                        continue
                    kind, text = ev
                    print(f"{now:%Y-%m-%d %H:%M:%S} {t['id']} {kind} at {price:.2f}")
                    if text and (kind != "fill" or notify_fill):
                        notify(cfg, t, text)

        now_wib = pd.Timestamp.now(tz=WIB)
        st = load_json(STATE, {})
        today = now_wib.date()
        had_signals = any(pd.Timestamp(t["id"]).tz_convert(WIB).date() == today for t in trades.values())
        if now_wib.hour >= rekap_hour and st.get("rekap_sent") != str(today) and had_signals:
            notify(cfg, {}, rekap_text(trades, today))
            save_json(STATE, dict(st, rekap_sent=str(today)))
            print("Rekap harian terkirim.")

        u = pd.Timestamp.now(tz="UTC")
        weekend = u.dayofweek == 5 or (u.dayofweek == 6 and u.hour < 21) or (u.dayofweek == 4 and u.hour >= 22)
        idle = not active and (weekend or not os.environ.get("TRACK_UNTIL_MINUTE"))
        if idle or time.time() + POLL_SECONDS > t_end:
            if polls:
                print(f"{pd.Timestamp.now(tz=WIB):%Y-%m-%d %H:%M} WIB: {len(active)} trade aktif, "
                      f"cek harga {polls}x, gagal {fails}x")
            break
        time.sleep(POLL_SECONDS)


if __name__ == "__main__":
    main()
