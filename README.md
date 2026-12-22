# XAU Signal Bot

Tiap jam bot ini mengecek candle H1 XAUUSD terakhir yang sudah close. Ia mencari 3 setup:

| Setup | Aturan |
|---|---|
| Trend Pullback | Tren H4 (EMA50 vs EMA200) searah, harga di atas/bawah EMA50 H1, limit di EMA20, SL 1,2×ATR |
| Order Block | Break of structure 10 candle searah tren H4, limit di candle berlawanan terakhir, SL di luar candle + 0,25×ATR |
| Liquidity Sweep | Wick menembus high/low hari sebelumnya lalu close kembali ke dalam, entry di close, SL di luar wick |

TP1 = 1,5R dan TP2 = 2,5R. Rencana kelolanya: tutup 50% di TP1, lalu geser SL ke entry.

**Peluang** di pesan adalah seberapa sering setup yang sama kena TP1/TP2 sebelum SL dalam ~2 tahun data H1 terakhir. Backtest dihitung ulang setiap jam, sudah dipotong spread, dan kalau satu candle menyentuh SL dan TP sekaligus, dianggap kena SL. Label kekuatannya:
- **STRONG**: rata-rata ≥ +0,15R per trade dengan minimal 100 trade
- **MEDIUM**: rata-rata ≥ +0,05R
- **WEAK**: rata-rata di atas 0
- Setup yang rata-rata historisnya rugi tidak dikirim sebagai sinyal.

## Perintah

```
py -3.12 signal_bot.py --backtest   statistik semua setup
py -3.12 signal_bot.py --dry-run    lihat pesan tanpa mengirim
py -3.12 signal_bot.py --chat-id    cari chat_id Telegram Anda
py -3.12 signal_bot.py --test       kirim pesan tes
py -3.12 signal_bot.py              cek dan kirim (dipakai tiap jam)
```

## Catatan

- Data harga diambil dari Yahoo `GC=F` (gold futures), karena tidak ada XAUUSD spot yang gratis. Kalau harga di broker Anda selisih tetap, misalnya broker lebih rendah $3, isi `"price_offset": -3` di `config.json`.
- `config.json` berisi token bot. Jangan dibagikan.
- Saat pasar tutup (akhir pekan), bot tidak mengirim apa-apa.
- Bukan saran keuangan. Hasil masa lalu tidak menjamin hasil berikutnya.

## Mode

Atur lewat `"mode"` di `config.json`:
- `"smc_replica"`: tiruan aturan grup SIGNAL AI TRADING SYSTEM. Tiap jam pasti ada BUY atau SELL: limit $2 dari market, SL $4, TP1 1,1R, TP2 1,9R. Angka peluangnya diambil dari hasil asli aturan ini di data 1 menit 12 bulan terakhir (`data/replica_stats.json`, dihitung oleh `analysis/replica_stats.py`). Backtest 2019–2026: rugi di setiap tahun.
- `"rules"`: 3 setup awal (Trend Pullback, Order Block, Liquidity Sweep). Cuma ngirim setup yang hasil historisnya positif.

Harga market di sinyal diambil dari harga spot XAUUSD live (gold-api.com) saat bot jalan. `price_offset` cuma dipakai kalau harga live itu gagal diambil.

## Catatan hasil & notifikasi TP/SL (tracker.py)

Setiap sinyal yang dikirim dicatat di `data/journal/signals.jsonl`. Task "XAU Signal Tracker" jalan tiap 5 menit, ngecek harga spot tiap 10 detik, lalu membalas sinyal aslinya di Telegram kalau:
- ✅ TP1 kena (setengah posisi close, SL geser ke entry)
- 🏆 TP2 kena
- ❌ SL kena
- ➖ balik ke entry setelah TP1
- ⌛ posisi masih jalan setelah 24 jam (ditutup di harga saat itu)

Limit yang tidak tersentuh dalam 1 jam dianggap batal dan tidak dihitung.
Setiap jam 23:00 WIB ada rekap: jumlah sinyal, TP/SL, winrate, total R, dan perkiraan $ per 0.01 lot (1R ≈ $4), sekaligus total sejak awal.

Opsi di `config.json`:
- `"notify_fill": true` untuk dapat notifikasi juga saat order ter-fill (default mati biar nggak terlalu ramai)
- `"rekap_hour_wib": 23` untuk mengubah jam rekap

Kirim rekap sekarang: `py -3.12 tracker.py --rekap`. Log: `tracker.log`. Hasil per trade: `data/journal/trades.json`.
Harga cuma dicek selama PC nyala. Mematikan tracker: `Unregister-ScheduledTask -TaskName "XAU Signal Tracker" -Confirm:$false`

## Berita besar & kalkulator lot

Di `config.json`:
- `"account_balance"`: modal akun Anda (USD), `"risk_percent"`: risiko per trade (%), `"contract_size"`: oz per 1.00 lot (umumnya 100; cek di broker). Lot = modal × risiko% ÷ ($4 SL × contract_size), dibulatkan ke bawah ke 0.01.
- `"news_mode"`: `"warn"` = sinyal tetap dikirim dengan peringatan ⚠️ kalau ada berita USD berdampak tinggi dalam 90 menit ke depan atau 30 menit terakhir; `"skip"` = sinyal di jam itu dilewati.
- `"news_alert"`: `true` = kirim peringatan sekitar 30 menit sebelum berita besar.
- `"news_currencies"`: mata uang berita yang dipantau (default `["USD"]`). Kalender dari ForexFactory, disimpan sementara 6 jam.

## Jalan di GitHub Actions (PC boleh mati)

Repo: https://github.com/bosskhei/xau-ai-bk — workflow `.github/workflows/bot.yml`.

- Tiap jam (cron `2 * * * *`, sering telat 5–30 menit) satu job: kirim sinyal, lalu `tracker.py`
  memantau TP/SL, peringatan berita, rekap harian, dan perintah Telegram sampai menit 58,
  lalu commit catatan (`state.json`, `data/journal/`) balik ke repo.
- Token dan chat id disimpan sebagai Secrets `TELEGRAM_BOT_TOKEN` dan `TELEGRAM_CHAT_ID`.
- Task Scheduler di PC sudah dimatikan supaya sinyal tidak dobel. Jalankan `git pull`
  sebelum mengubah apa pun di folder ini, karena bot commit tiap jam.

## Perintah Telegram

Dijawab oleh `tracker.py` (hanya dari chat yang ada di `TELEGRAM_CHAT_ID`), biasanya dalam ±10 detik,
kadang beberapa menit di sekitar pergantian jam:

- `/sinyal` — sinyal dari candle 1 jam terakhir sekarang juga; ikut dicatat dan dipantau TP/SL-nya.
- `/rekap` — hasil hari ini dan sejak awal.
- `/start` atau `/help` — daftar perintah.

Di akhir pekan tracker hanya jalan sebentar tiap jam, jadi perintah bisa baru dijawab sampai 1 jam kemudian.
