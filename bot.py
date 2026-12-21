"""Top-Mover-Bot: schickt per Telegram die größten Gewinner und Verlierer.
Aktien: S&P 500 (Yahoo, inkl. Vorbörse, ca. 15 Min verzögert) | Krypto: Bitvavo (24h, EUR-Märkte)
Keine Handelssignale, nur eine Rangliste ohne Schwellen. Läuft per GitHub Actions (movers.yml)."""
import html
import os
import re
import sys
from datetime import datetime, timedelta, timezone
from io import StringIO
from urllib.parse import quote
from zoneinfo import ZoneInfo

import pandas as pd
import requests
import yfinance as yf

# ---------- Einstellungen ----------
TOP_N = 8                     # so viele Gewinner und Verlierer bei Aktien
CRYPTO_N = 8                  # so viele Gewinner und Verlierer bei Krypto
CRYPTO_MIN_VOL = 200_000      # Krypto: mindestens so viel € Handelsvolumen in 24h (filtert Mini-Coins)
EXTRA_STOCKS = []             # zusätzliche US-Aktien, z. B. ["PLTR", "COIN"]
SECTOR_MIN = 3                # Sektor-Zeile: Branche braucht mindestens 3 Aktien
SECTOR_MOVE = 0.02            # ... und einen Durchschnitt von mindestens 2 %
HEADLINES_FOR = 3             # Schlagzeilen zu den so vielen größten Bewegungen
ACTIVE_FROM, ACTIVE_TO = 8, 23   # nur zwischen 8 und 23 Uhr deutscher Zeit senden
MAX_AGE_MIN = 90              # Kerzen älter als das gelten als "Börse geschlossen"
BITVAVO = "https://api.bitvavo.com/v2"
# -----------------------------------

TOKEN = os.environ.get("TELEGRAM_TOKEN", "")
CHAT_ID = os.environ.get("TELEGRAM_CHAT_ID", "")
BERLIN = ZoneInfo("Europe/Berlin")
STABLE = {"USDT", "USDC", "DAI", "USDE", "FDUSD", "TUSD", "USDS", "PYUSD", "USD1", "USDD", "EURC", "EURT"}
FALLBACK = ["AAPL", "MSFT", "NVDA", "TSLA", "AMZN", "GOOGL", "META", "AMD", "NFLX", "AVGO", "CRWD", "PANW"]


def send(text):
    if not TOKEN or not CHAT_ID:
        print("[Kein Telegram-Token gesetzt]\n" + text)
        return
    chunk = ""
    for line in text.split("\n"):
        if len(chunk) + len(line) > 3600:
            _post(chunk); chunk = ""
        chunk += line + "\n"
    if chunk.strip():
        _post(chunk)


def _post(text):
    r = requests.post(f"https://api.telegram.org/bot{TOKEN}/sendMessage",
                      data={"chat_id": CHAT_ID, "text": text}, timeout=20)
    if not r.ok:
        print("Telegram-Fehler:", r.text)


def get_sp500():
    """S&P-500-Symbole und Branchen (Wikipedia). Fallback: kleine Liste."""
    sectors = {}
    try:
        r = requests.get("https://en.wikipedia.org/wiki/List_of_S%26P_500_companies",
                         headers={"User-Agent": "Mozilla/5.0 moverbot"}, timeout=30)
        r.raise_for_status()
        tab = pd.read_html(StringIO(r.text))[0]
        syms = [x.replace(".", "-") for x in tab["Symbol"].astype(str)]
        for s, sub in zip(syms, tab["GICS Sub-Industry"]):
            sectors[s] = str(sub)
        print(f"S&P 500: {len(syms)} Symbole geladen")
    except Exception as e:
        print("S&P-500-Liste nicht ladbar, nutze Fallback:", e)
        syms = list(FALLBACK)
    return list(dict.fromkeys(syms + EXTRA_STOCKS)), sectors


def download(symbols, interval, period, prepost=False, chunk=50):
    out = {}
    for i in range(0, len(symbols), chunk):
        part = symbols[i:i + chunk]
        try:
            data = yf.download(part, period=period, interval=interval, group_by="ticker",
                               threads=True, progress=False, auto_adjust=False, prepost=prepost)
        except Exception as e:
            print("Download-Fehler:", e); continue
        for s in part:
            try:
                if isinstance(data.columns, pd.MultiIndex):
                    if s not in data.columns.get_level_values(0):
                        continue
                    df = data[s]
                else:
                    df = data
                df = df.dropna(subset=["Close"])
                if not df.empty:
                    out[s] = df
            except Exception:
                continue
    return out


def headlines(sym, crypto=False, n=2):
    """Bis zu n Schlagzeilen aus freien RSS-Feeds. Reiner Text, wird nur angezeigt."""
    try:
        if crypto:
            url = "https://news.google.com/rss/search?q=" + quote(sym + " crypto when:1d") + "&hl=en-US&gl=US&ceid=US:en"
        else:
            url = f"https://feeds.finance.yahoo.com/rss/2.0/headline?s={quote(sym)}&region=US&lang=en-US"
        r = requests.get(url, timeout=15, headers={"User-Agent": "Mozilla/5.0"})
        out = []
        for t in re.findall(r"<item>.*?<title>(.*?)</title>", r.text, re.S)[:n]:
            t = re.sub(r"<!\[CDATA\[|\]\]>", "", t)
            t = html.unescape(re.sub(r"<[^>]+>", "", t)).strip()
            if t:
                out.append(t[:110])
        return out
    except Exception:
        return []


def prev_closes(d1, today):
    """Letzter offizieller Schlusskurs VOR dem heutigen US-Handelstag aus den Tageskerzen."""
    out = {}
    for s, df in d1.items():
        try:
            idx = pd.DatetimeIndex(df.index)
            dates = idx.tz_localize(None).date if idx.tz is None else idx.tz_convert("America/New_York").date
            old = df[[d < today for d in dates]]
            if not old.empty:
                out[s] = float(old["Close"].iloc[-1])
        except Exception:
            continue
    return out


def stock_stats(df, prev_close):
    """Bewegung zum Vortagesschluss und Volumen im Vergleich zu üblich (bis zur selben Uhrzeit)."""
    if df.index.tz is None:
        return None
    df = df.tz_convert("America/New_York")
    mins = df.index.hour * 60 + df.index.minute
    df = df[(mins >= 240) & (mins < 960)]            # Vorbörse + reguläre Börsenzeit
    if len(df) < 60:
        return None
    last = df.index[-1]
    today = df[df.index.date == last.date()]
    prev = df[df.index.date < last.date()]
    if prev_close is None:
        reg = prev[(prev.index.hour * 60 + prev.index.minute) >= 570]
        if reg.empty:
            return None
        prev_close = float(reg.groupby(reg.index.date)["Close"].last().iloc[-1])
    price = float(today["Close"].iloc[-1])
    cutoff = last.hour * 60 + last.minute
    pm = prev.index.hour * 60 + prev.index.minute
    sel = prev[pm <= cutoff]
    hist = sel.groupby(sel.index.date)["Volume"].sum().iloc[-20:]
    vr = float(today["Volume"].sum() / hist.mean()) if len(hist) >= 5 and hist.mean() > 0 else None
    return {"move": price / prev_close - 1, "price": price, "vr": vr, "last": last}


def stock_section(now_utc):
    syms, sectors = get_sp500()
    d15 = download(syms, "15m", "30d", prepost=True)
    print(f"15m-Daten für {len(d15)} von {len(syms)} Aktien")
    if not d15:
        return None, "⚠️ Aktiendaten von Yahoo nicht verfügbar."
    ny_today = max(df.index[-1] for df in d15.values()).tz_convert("America/New_York").date()
    d1 = download(list(d15), "1d", "10d")
    pc = prev_closes(d1, ny_today)
    rows = []
    for s, df in d15.items():
        try:
            st = stock_stats(df, pc.get(s))
        except Exception:
            continue
        if st and now_utc - st["last"].to_pydatetime() <= timedelta(minutes=MAX_AGE_MIN):
            rows.append({"sym": s, **st, "sub": sectors.get(s, "")})
    print(f"{len(rows)} Aktien mit frischen Kursen")
    if len(rows) < 50:
        return None, None                           # Börse geschlossen (oder Feiertag)
    mins = pd.Series([r["last"].hour * 60 + r["last"].minute for r in rows]).median()
    session = "Vorbörse" if mins < 570 else "Börse geöffnet"
    ups = sorted([r for r in rows if r["move"] > 0], key=lambda r: -r["move"])[:TOP_N]
    downs = sorted([r for r in rows if r["move"] < 0], key=lambda r: r["move"])[:TOP_N]

    def line(i, r):
        vol = f"Vol {r['vr']:.1f}x" if r["vr"] else "Vol –"
        return f"{i}. {r['sym']} {100 * r['move']:+.1f}% | {vol} | {r['sub'][:24]}"

    lines = [f"📊 US-Aktien ({session}) – {now_utc.astimezone(BERLIN):%H:%M} Uhr",
             "Kurse ca. 15 Min verzögert. Vol = Handelsvolumen im Vergleich zu üblich.", "",
             "🟢 Größte Gewinner"] + [line(i, r) for i, r in enumerate(ups, 1)] + \
            ["", "🔴 Größte Verlierer"] + [line(i, r) for i, r in enumerate(downs, 1)]

    groups = {}
    for r in rows:
        if r["sub"]:
            groups.setdefault(r["sub"], []).append(r)
    hot = []
    for sub, mem in groups.items():
        if len(mem) >= SECTOR_MIN:
            med = float(pd.Series([m["move"] for m in mem]).median())
            if abs(med) >= SECTOR_MOVE:
                hot.append((abs(med), med, sub, sorted(mem, key=lambda m: -abs(m["move"]))[:3], len(mem)))
    if hot:
        lines += ["", "🏭 Branchen in Bewegung"]
        for _, med, sub, top, n in sorted(hot, key=lambda h: -h[0])[:3]:
            lines.append(f"• {sub} ({n} Aktien): Ø {100 * med:+.1f}% – " + ", ".join(f"{m['sym']} {100 * m['move']:+.1f}%" for m in top))

    big = sorted(ups + downs, key=lambda r: -abs(r["move"]))[:HEADLINES_FOR]
    news = []
    for r in big:
        hl = headlines(r["sym"])
        if hl:
            news += [f"{r['sym']}:"] + ["• " + h for h in hl]
    if news:
        lines += ["", "📰 Schlagzeilen"] + news
    lines += ["", "Nur eine Übersicht, keine Handelsempfehlung."]
    return "\n".join(lines), None


def crypto_section(now_utc):
    try:
        r = requests.get(f"{BITVAVO}/ticker/24h", timeout=30)
        r.raise_for_status()
        data = r.json()
    except Exception as e:
        print("Bitvavo nicht erreichbar:", e)
        return "⚠️ Kryptodaten von Bitvavo nicht verfügbar."
    rows = []
    for x in data:
        m = x.get("market", "")
        if not m.endswith("-EUR") or m[:-4] in STABLE:
            continue
        try:
            o, last, vq = float(x["open"]), float(x["last"]), float(x.get("volumeQuote") or 0)
        except Exception:
            continue
        if o > 0 and vq >= CRYPTO_MIN_VOL:
            rows.append({"sym": m[:-4], "move": last / o - 1, "price": last, "vol": vq})
    print(f"{len(rows)} Krypto-Märkte mit genug Volumen")
    if not rows:
        return None
    ups = sorted([r for r in rows if r["move"] > 0], key=lambda r: -r["move"])[:CRYPTO_N]
    downs = sorted([r for r in rows if r["move"] < 0], key=lambda r: r["move"])[:CRYPTO_N]

    def line(i, r):
        d = 2 if r["price"] >= 10 else 4 if r["price"] >= 0.1 else 6
        vol = f"{r['vol'] / 1e6:.1f} Mio €" if r["vol"] >= 1e6 else f"{r['vol'] / 1e3:.0f} Tsd €"
        return f"{i}. {r['sym']} {100 * r['move']:+.1f}% | {r['price']:.{d}f} € | Vol {vol}"

    lines = [f"🪙 Krypto 24h (Bitvavo) – {now_utc.astimezone(BERLIN):%H:%M} Uhr", "",
             "🟢 Größte Gewinner"] + [line(i, r) for i, r in enumerate(ups, 1)] + \
            ["", "🔴 Größte Verlierer"] + [line(i, r) for i, r in enumerate(downs, 1)]
    news = []
    for r in sorted(ups + downs, key=lambda r: -abs(r["move"]))[:2]:
        hl = headlines(r["sym"], crypto=True)
        if hl:
            news += [f"{r['sym']}:"] + ["• " + h for h in hl]
    if news:
        lines += ["", "📰 Schlagzeilen"] + news
    lines += ["", "Nur eine Übersicht, keine Handelsempfehlung."]
    return "\n".join(lines)


def main():
    if os.environ.get("TEST_MESSAGE"):
        send("✅ Mover-Bot läuft und ist mit Telegram verbunden.")
        return
    now_utc = datetime.now(timezone.utc)
    hour_de = now_utc.astimezone(BERLIN).hour
    if not os.environ.get("FORCE") and not (ACTIVE_FROM <= hour_de < ACTIVE_TO):
        print(f"Außerhalb {ACTIVE_FROM}-{ACTIVE_TO} Uhr, nichts gesendet.")
        return
    try:
        text, warn = stock_section(now_utc)
        if text:
            send(text)
        elif warn and now_utc.astimezone(ZoneInfo("America/New_York")).weekday() < 5:
            send(warn)
    except Exception as e:
        print("Aktien-Teil Fehler:", e)
        send(f"⚠️ Aktien-Teil fehlgeschlagen: {str(e)[:150]}")
    try:
        text = crypto_section(now_utc)
        if text:
            send(text)
    except Exception as e:
        print("Krypto-Teil Fehler:", e)
        send(f"⚠️ Krypto-Teil fehlgeschlagen: {str(e)[:150]}")


if __name__ == "__main__":
    sys.exit(main())
