"""Telegram-Signalbot für Aktien & Krypto (Daten via yfinance, kein API-Key nötig)."""
import html
import json
import os
import re
import sys
import time
from datetime import datetime, timedelta, timezone
from io import StringIO
from urllib.parse import quote
from pathlib import Path

import numpy as np
import pandas as pd
import requests
import yfinance as yf

# ---------- Einstellungen ----------
EXTRA_STOCKS = ["SAP.DE", "SIE.DE", "ALV.DE", "RHM.DE"]   # zusätzlich zum S&P 500
CRYPTO_TOP_N = 50    # Top-N Kryptos nach Marktkapitalisierung (CoinGecko)
BITVAVO = "https://api.bitvavo.com/v2"   # Krypto-Kurse direkt von Bitvavo (EUR-Märkte)
SHORTS_STOCKS = True   # True = bei Aktien auch SHORT-Signale senden
SHORTS_CRYPTO = True    # True = bei Krypto auch SHORT-/Verkaufs-Signale senden
MAX_SIGNALS = 10     # maximal so viele Nachrichten pro Lauf (beste Scores zuerst)
FALLBACK_STOCKS = ["AAPL", "MSFT", "NVDA", "TSLA", "AMZN", "GOOGL", "META", "AMD", "NFLX", "AVGO"]
STOCK_TF = ["1h", "1d"]    # Zeitebenen für Aktien (Yahoo: 15m, 30m, 1h, 1d)
CRYPTO_TF = ["1h", "4h"]   # Zeitebenen für Krypto (Bitvavo: 15m, 30m, 1h, 4h, 1d)
PERIODS = {"15m": "60d", "30m": "60d", "1h": "60d", "1d": "2y"}   # Historie für die Indikatoren (EMA200 braucht >210 Kerzen)
MIN_SCORE = 3        # Mindestpunktzahl für ein Signal
ATR_STOP = 1.5       # Stop-Loss = 1.5 x ATR
ATR_TARGET = 3.0     # Ziel = 3 x ATR (CRV 1:2)
STATE_FILE = Path("state.json")
# --- Signal-Auswertung (Erfolgskontrolle) ---
LOG_FILE = Path("signals_log.json")
REPORT_HOUR_UTC = 18     # täglicher Bericht ab dieser Uhrzeit (UTC; 18 = 20 Uhr Sommerzeit / 19 Uhr Winterzeit)
NOTIFY_CLOSED = False    # True = jedes abgeschlossene Signal sofort melden (viele Nachrichten)
FEE_STOCK = 0.001        # angenommene Gebühr+Spread pro Order (Aktien)
FEE_CRYPTO = 0.0025      # angenommene Gebühr pro Order (Krypto)
MAX_HOLD = {"15m": 64, "30m": 56, "1h": 48, "4h": 30, "1d": 20}   # nach so vielen Kerzen gilt ein Signal als beendet
# --- Preisstruktur-Filter ---
USE_SR = True          # Unterstützung/Widerstand berücksichtigen
SR_LOOKBACK = 50       # Hoch/Tief der letzten 50 Kerzen = Widerstand/Unterstützung
SR_NEAR_ATR = 1.0      # "nah" = innerhalb von 1 x ATR
USE_CANDLES = True     # Kerzenmuster (Hammer, Shooting Star, Engulfing) als Zusatzpunkt
BTC_FILTER = True      # Krypto-LONGs nur, wenn Bitcoin nicht im Abwärtstrend ist
# --- Trend-Filter ---
HTF_FILTER = True      # Signale nur in Richtung des Trends der nächsthöheren Zeitebene
HTF_STOCK = {"15m": "1h", "30m": "1h", "1h": "1d"}                # Aktien: Signal-Ebene -> höhere Ebene
HTF_CRYPTO = {"15m": "1h", "30m": "1h", "1h": "4h", "4h": "1d"}   # Krypto
USE_ADX = True         # ADX: Trendstärke
ADX_MIN = 20           # darunter = Seitwärtsphase: reine Trend-Signale (MACD/Bollinger) werden verworfen
ADX_STRONG = 25        # ab hier +1 Punkt für Trend-Signale
# --- Ausreißer-/Sektor-Alarm (Daytrading, Stufe 1: nur Alarm + Auswertung) ---
SWING_SIGNALS = True   # False = die bisherigen Swing-Signale (1h/4h/1d) nicht mehr senden
ALERTS = True          # Ausreißer- und Sektor-Alarme an/aus
ALERT_BARS = 4         # Fenster: letzte 4 abgeschlossene 15m-Kerzen (= 1 Stunde)
ALERT_Z = 4.0          # Bewegung mindestens so viele "normale Schwankungen" (Sigma) groß
ALERT_VOL = 3.0        # Volumen mindestens 3x so hoch wie zur selben Tageszeit üblich
ALERT_MIN_MOVE = {"stock": 0.01, "crypto": 0.015}   # und mindestens 1 % (Aktien) / 1,5 % (Krypto)
ALERT_COOLDOWN_H = 3   # pro Symbol höchstens alle 3 Stunden ein Alarm
ALERT_MAX_AGE_MIN = 90 # nur frische Kerzen (keine Alarme aus geschlossenen Märkten)
ALERT_PERIOD = "30d"   # Yahoo-Historie der 15m-Kerzen
SECTOR_MIN = 3         # Sektor-Alarm ab 3 Aktien derselben Branche in gleicher Richtung
MAX_ALERT_MSGS = 6     # maximal so viele Alarm-Nachrichten pro Lauf
ALERT_H1, ALERT_H3 = 4, 12   # Auswertung: nach 4 Kerzen (1h) und 12 Kerzen (3h) nach dem Einstieg
# -----------------------------------

TOKEN = os.environ.get("TELEGRAM_TOKEN", "")
CHAT_ID = os.environ.get("TELEGRAM_CHAT_ID", "")


def ema(s, n):
    return s.ewm(span=n, adjust=False).mean()


def add_indicators(df):
    c = df["Close"]
    df["ema50"], df["ema200"] = ema(c, 50), ema(c, 200)
    delta = c.diff()
    up = delta.clip(lower=0).ewm(alpha=1 / 14, adjust=False).mean()
    down = (-delta.clip(upper=0)).ewm(alpha=1 / 14, adjust=False).mean()
    df["rsi"] = 100 - 100 / (1 + up / down)
    macd = ema(c, 12) - ema(c, 26)
    df["macd_h"] = macd - ema(macd, 9)
    ma, sd = c.rolling(20).mean(), c.rolling(20).std()
    df["bb_up"], df["bb_lo"] = ma + 2 * sd, ma - 2 * sd
    tr = pd.concat([df["High"] - df["Low"],
                    (df["High"] - c.shift()).abs(),
                    (df["Low"] - c.shift()).abs()], axis=1).max(axis=1)
    df["atr"] = tr.ewm(alpha=1 / 14, adjust=False).mean()
    df["vol_ratio"] = df["Volume"] / df["Volume"].rolling(20).mean()

    # Unterstützung / Widerstand: Hoch/Tief der letzten Kerzen (ohne die aktuelle)
    df["res"] = df["High"].shift(1).rolling(SR_LOOKBACK).max()
    df["sup"] = df["Low"].shift(1).rolling(SR_LOOKBACK).min()

    # ADX (Trendstärke, Wilder)
    up_move, down_move = df["High"].diff(), -df["Low"].diff()
    plus_dm = pd.Series(np.where((up_move > down_move) & (up_move > 0), up_move, 0.0), index=df.index)
    minus_dm = pd.Series(np.where((down_move > up_move) & (down_move > 0), down_move, 0.0), index=df.index)
    plus_di = 100 * plus_dm.ewm(alpha=1 / 14, adjust=False).mean() / df["atr"]
    minus_di = 100 * minus_dm.ewm(alpha=1 / 14, adjust=False).mean() / df["atr"]
    dx = 100 * (plus_di - minus_di).abs() / (plus_di + minus_di)
    df["adx"] = dx.ewm(alpha=1 / 14, adjust=False).mean()

    # Kerzenmuster
    o, h, l = df["Open"], df["High"], df["Low"]
    body, rng = (c - o).abs(), h - l
    lower = pd.concat([o, c], axis=1).min(axis=1) - l
    upper = h - pd.concat([o, c], axis=1).max(axis=1)
    hammer = (rng > 0) & (lower >= 2 * body) & (upper <= 0.3 * rng)
    star = (rng > 0) & (upper >= 2 * body) & (lower <= 0.3 * rng)
    bull_eng = (c.shift() < o.shift()) & (c > o) & (o <= c.shift()) & (c >= o.shift())
    bear_eng = (c.shift() > o.shift()) & (c < o) & (o >= c.shift()) & (c <= o.shift())
    df["pat_bull"] = np.select([bull_eng, hammer], ["Bullish Engulfing", "Hammer"], "")
    df["pat_bear"] = np.select([bear_eng, star], ["Bearish Engulfing", "Shooting Star"], "")
    return df


def evaluate(df):
    """Bewertet die letzte ABGESCHLOSSENE Kerze. Gibt Signal-Dict oder None zurück."""
    if len(df) < 210:
        return None
    return signal_from_rows(df.iloc[-2], df.iloc[-3], str(df.index[-2]))


def signal_from_rows(r, p, candle):
    """Bewertet eine Kerze r (p = Vorgängerkerze). Wird auch vom Backtest genutzt."""
    vol_ok = pd.notna(r.vol_ratio) and r.vol_ratio > 1.5

    for side in ("LONG", "SHORT"):
        long = side == "LONG"
        score, why = 0, []
        trigger = trend_trig = rsi_trig = False

        if long and r.Close > r.ema200 and r.ema50 > r.ema200:
            score += 1; why.append("Aufwärtstrend (Kurs & EMA50 > EMA200)")
        if not long and r.Close < r.ema200 and r.ema50 < r.ema200:
            score += 1; why.append("Abwärtstrend (Kurs & EMA50 < EMA200)")

        if long and p.macd_h <= 0 < r.macd_h:
            score += 2; trigger = trend_trig = True; why.append("MACD bullisches Kreuz")
        if not long and p.macd_h >= 0 > r.macd_h:
            score += 2; trigger = trend_trig = True; why.append("MACD bärisches Kreuz")

        if long and p.rsi < 30 <= r.rsi:
            score += 2; trigger = rsi_trig = True; why.append(f"RSI dreht aus überverkauft ({r.rsi:.0f})")
        if not long and p.rsi > 70 >= r.rsi:
            score += 2; trigger = rsi_trig = True; why.append(f"RSI dreht aus überkauft ({r.rsi:.0f})")

        if long and r.Close > r.bb_up and p.Close <= p.bb_up:
            score += 2; trigger = trend_trig = True; why.append("Ausbruch über oberes Bollinger-Band")
        if not long and r.Close < r.bb_lo and p.Close >= p.bb_lo:
            score += 2; trigger = trend_trig = True; why.append("Bruch des unteren Bollinger-Bands")

        if vol_ok and trigger:
            score += 1; why.append(f"Volumen {r.vol_ratio:.1f}x über Schnitt")

        if not trigger:
            continue
        price, atr = float(r.Close), float(r.atr)

        if USE_ADX and pd.notna(r.adx):
            if r.adx < ADX_MIN and not rsi_trig:
                continue                              # Seitwärtsphase: Trend-Signale unzuverlässig
            if r.adx >= ADX_STRONG and trend_trig:
                score += 1; why.append(f"Starker Trend (ADX {r.adx:.0f})")

        if USE_SR and pd.notna(r.res) and pd.notna(r.sup) and atr > 0:
            near = SR_NEAR_ATR * atr
            if long:
                if 0 < r.res - price < near:
                    continue                      # Widerstand direkt über dem Kurs
                if 0 <= price - r.sup <= near:
                    score += 1; why.append("Nähe zur Unterstützung")
            else:
                if 0 < price - r.sup < near:
                    continue                      # Unterstützung direkt unter dem Kurs
                if 0 <= r.res - price <= near:
                    score += 1; why.append("Nähe zum Widerstand")

        if USE_CANDLES:
            pat = r.pat_bull if long else r.pat_bear
            if pat:
                score += 1; why.append(f"Kerzenmuster: {pat}")

        if score >= MIN_SCORE:
            sign = 1 if long else -1
            return {
                "side": side, "score": score, "why": why, "price": price,
                "res": float(r.res) if pd.notna(r.res) else None,
                "sup": float(r.sup) if pd.notna(r.sup) else None,
                "stop": price - sign * ATR_STOP * atr,
                "target": price + sign * ATR_TARGET * atr,
                "candle": candle,
            }
    return None


SECTOR_MAP = {}   # Symbol -> (Sektor, Branche), aus der S&P-500-Liste


def get_sp500():
    try:
        r = requests.get("https://en.wikipedia.org/wiki/List_of_S%26P_500_companies",
                         headers={"User-Agent": "Mozilla/5.0 signalbot"}, timeout=30)
        r.raise_for_status()
        tab = pd.read_html(StringIO(r.text))[0]
        syms = [x.replace(".", "-") for x in tab["Symbol"].astype(str)]
        try:
            for sy, sec, sub in zip(syms, tab["GICS Sector"], tab["GICS Sub-Industry"]):
                SECTOR_MAP[sy] = (str(sec), str(sub))
        except Exception as e:
            print("Branchen nicht ladbar:", e)
        print(f"S&P 500: {len(syms)} Symbole geladen")
        return syms
    except Exception as e:
        print("S&P-500-Liste nicht ladbar, nutze Fallback:", e)
        return FALLBACK_STOCKS


STABLE = {"USDT", "USDC", "DAI", "USDE", "FDUSD", "TUSD", "USDS", "PYUSD", "USD1", "USDD", "BUIDL", "USDTB"}


def get_top_crypto():
    """Top-N Coins (CoinGecko-Rang), die bei Bitvavo gegen EUR handelbar sind."""
    try:
        m = requests.get(f"{BITVAVO}/markets", timeout=30)
        m.raise_for_status()
        avail = {x["base"] for x in m.json()
                 if x.get("quote") == "EUR" and x.get("status") == "trading"}
    except Exception as e:
        print("Bitvavo-Marktliste nicht ladbar:", e)
        return []

    ranked = []
    try:
        r = requests.get("https://api.coingecko.com/api/v3/coins/markets",
                         params={"vs_currency": "usd", "order": "market_cap_desc",
                                 "per_page": 150, "page": 1}, timeout=30)
        r.raise_for_status()
        for c in r.json():
            sym, name = c["symbol"].upper(), c["name"].lower()
            if sym in STABLE or any(w in name for w in ("wrapped", "staked", "bridged", "usd", "stable")):
                continue
            if sym in avail:
                ranked.append(sym)
    except Exception as e:
        print("CoinGecko nicht ladbar, nutze Bitvavo-Handelsvolumen:", e)

    if not ranked:
        try:
            t = requests.get(f"{BITVAVO}/ticker/24h", timeout=30).json()
            t = [x for x in t if x["market"].endswith("-EUR")
                 and x["market"][:-4] in avail and x["market"][:-4] not in STABLE]
            t.sort(key=lambda x: float(x.get("volumeQuote") or 0), reverse=True)
            ranked = [x["market"][:-4] for x in t]
        except Exception as e:
            print("Bitvavo-Ticker nicht ladbar:", e)

    out = [f"{s}-EUR" for s in ranked[:CRYPTO_TOP_N]]
    print(f"Krypto: {len(out)} Bitvavo-Märkte geladen")
    return out


def fetch_bitvavo(markets, interval):
    """Holt 1h-Kerzen direkt von Bitvavo (öffentliche API, kein Key nötig)."""
    out = {}
    for mk in markets:
        try:
            params = {"interval": interval, "limit": 500}
            r = requests.get(f"{BITVAVO}/{mk}/candles", params=params, timeout=20)
            if r.status_code == 429:
                time.sleep(15)
                r = requests.get(f"{BITVAVO}/{mk}/candles", params=params, timeout=20)
            r.raise_for_status()
            rows = r.json()
            if not rows:
                continue
            df = pd.DataFrame([row[:6] for row in rows],
                              columns=["ts", "Open", "High", "Low", "Close", "Volume"])
            df["ts"] = pd.to_datetime(df["ts"].astype("int64"), unit="ms", utc=True)
            out[mk] = df.set_index("ts").astype(float).sort_index()
        except Exception as e:
            print(mk, "Fehler:", e)
        time.sleep(0.1)
    return out


def download(symbols, interval, chunk_size=50, period=None):
    """Lädt Kerzen in Blöcken (viel schneller als einzeln). Gibt {symbol: DataFrame} zurück."""
    out = {}
    for i in range(0, len(symbols), chunk_size):
        chunk = symbols[i:i + chunk_size]
        try:
            data = yf.download(chunk, period=period or PERIODS.get(interval, "60d"), interval=interval, group_by="ticker",
                               threads=True, progress=False, auto_adjust=False)
        except Exception as e:
            print("Download-Fehler:", e); continue
        for sym in chunk:
            try:
                if isinstance(data.columns, pd.MultiIndex):
                    if sym not in data.columns.get_level_values(0):
                        continue
                    df = data[sym]
                else:
                    df = data
                df = df.dropna(subset=["Close"])
                if not df.empty:
                    out[sym] = df
            except Exception:
                continue
    return out


def trend_map(data):
    """Trend je Symbol auf einer Zeitebene: Schlusskurs der letzten abgeschlossenen Kerze über/unter EMA50."""
    out = {}
    for sym, df in data.items():
        try:
            if len(df) < 60:
                continue
            c = df["Close"]
            out[sym] = "up" if c.iloc[-2] > ema(c, 50).iloc[-2] else "down"
        except Exception:
            continue
    return out


def send(text):
    if not TOKEN or not CHAT_ID:
        print("[Kein Telegram-Token gesetzt] " + text)
        return
    resp = requests.post(f"https://api.telegram.org/bot{TOKEN}/sendMessage",
                         data={"chat_id": CHAT_ID, "text": text}, timeout=20)
    if not resp.ok:
        print("Telegram-Fehler:", resp.text)


def fmt(sym, sig, tf):
    icon = "🟢" if sig["side"] == "LONG" else "🔴"
    crypto = sym.endswith("-EUR")
    kind = "Krypto (Bitvavo)" if crypto else "Aktie"
    cur = "€" if sym.endswith(("-EUR", ".DE")) else "$"
    p = sig["price"]
    d = 2 if p >= 10 else 4 if p >= 0.1 else 6
    return (f"{icon} {sig['side']}-Signal: {sym}\n"
            f"⏱ Zeitebene: {tf}  |  {kind}\n"
            f"Score: {sig['score']}\n"
            f"Preis: {p:.{d}f} {cur}\n"
            f"Stop-Loss: {sig['stop']:.{d}f} {cur}\n"
            f"Ziel: {sig['target']:.{d}f} {cur}\n"
            + (f"Widerstand: {sig['res']:.{d}f} {cur} | Unterstützung: {sig['sup']:.{d}f} {cur}\n"
               if sig.get("res") and sig.get("sup") else "")
            + "\n"
            + "\n".join("• " + w for w in sig["why"])
            + "\n\n⚠️ Keine Anlageberatung.")


def load_log():
    try:
        log = json.loads(LOG_FILE.read_text()) if LOG_FILE.exists() else {}
    except Exception:
        log = {}
    log.setdefault("open", [])
    log.setdefault("closed", [])
    log.setdefault("last_report", "")
    log.setdefault("alerts_open", [])
    log.setdefault("alerts_closed", [])
    log.setdefault("alert_last", {})
    return log


VARIANTS = ["base", "2/4", "3/6", "mirror"]
EXTRA_VARIANTS = {"2/4": (2.0, 4.0), "3/6": (3.0, 6.0)}   # (Stop, Ziel) in ATR


def variant_levels(sg, name):
    """Gibt (long?, Stop, Ziel) für eine Auswertungs-Variante zurück."""
    e, long = sg["entry"], sg["side"] == "LONG"
    atr = sg.get("atr") or abs(e - sg["stop"]) / ATR_STOP
    if name == "base":
        return long, sg["stop"], sg["target"]
    if name == "mirror":                      # gleiche Abstände, aber Gegenrichtung
        return (not long), 2 * e - sg["stop"], 2 * e - sg["target"]
    ks, kt = EXTRA_VARIANTS[name]
    sign = 1 if long else -1
    return long, e - sign * ks * atr, e + sign * kt * atr


def resolve(after, long, stop, target, hold):
    """Spielt die Kerzen nach dem Signal durch. Gibt (Grund, Ausstiegskurs) oder None zurück."""
    for hi, lo in zip(after["High"].values[:hold], after["Low"].values[:hold]):
        if long:
            if lo <= stop:
                return "stop", stop              # bei beidem in einer Kerze: Stop zuerst
            if hi >= target:
                return "ziel", target
        else:
            if hi >= stop:
                return "stop", stop
            if lo <= target:
                return "ziel", target
    if len(after) >= hold:
        return "zeit", float(after["Close"].values[hold - 1])
    return None


def res_of(sg, name="base"):
    if "res" in sg and sg["res"]:
        return sg["res"].get(name)
    if name == "base" and "reason" in sg:         # alte Einträge ohne Varianten
        return {"reason": sg["reason"], "exit": sg["exit"], "net": sg["net"], "r": sg["r"]}
    return None


def update_open(log, cache):
    """Prüft offene Signale gegen neue Kerzen (alle Varianten). Gibt Signale zurück, deren Basis-Variante neu beendet wurde."""
    now_iso = datetime.now(timezone.utc).isoformat(timespec="minutes")
    still, done, newly = [], [], []
    for sg in log["open"]:
        kind = "crypto" if sg["sym"].endswith("-EUR") else "stocks"
        df = cache.get((kind, sg["tf"]), {}).get(sg["sym"])
        if df is None or len(df) < 3:
            still.append(sg); continue
        df = df.iloc[:-1]                                   # nur abgeschlossene Kerzen
        idx = df.index.tz_localize("UTC") if df.index.tz is None else df.index
        ts = pd.Timestamp(sg["candle"])
        ts = ts.tz_localize("UTC") if ts.tzinfo is None else ts
        after = df[idx > ts]
        hold = MAX_HOLD.get(sg["tf"], 48)
        fee = FEE_CRYPTO if sg["sym"].endswith("-EUR") else FEE_STOCK
        res = sg.setdefault("res", {})
        had_base = "base" in res
        for name in VARIANTS:
            if name in res:
                continue
            long, stop, target = variant_levels(sg, name)
            out = resolve(after, long, stop, target, hold)
            if out is None:
                continue
            reason, px = out
            e = sg["entry"]
            net = (px - e) / e * (1 if long else -1) - 2 * fee
            risk = abs(e - stop) / e
            res[name] = {"reason": reason, "exit": float(px), "net": net,
                         "r": net / risk if risk > 0 else 0.0, "t": now_iso}
        if "base" in res and not had_base:
            newly.append(sg)
        aged = len(after) >= hold          # Zeitlimit abgelaufen: dann sind garantiert alle Varianten beendet
        if len(res) == len(VARIANTS) and aged:
            sg["closed_at"] = now_iso
            sg["aged"] = True
            done.append(sg)
        elif datetime.now(timezone.utc) - datetime.fromisoformat(sg["sent_at"].replace("Z", "+00:00")).replace(
                tzinfo=timezone.utc) > timedelta(days=60) if sg.get("sent_at", "").startswith("20") else False:
            continue                       # Altlast ohne Daten nach 60 Tagen verwerfen
        else:
            still.append(sg)
    log["open"] = still
    log["closed"] = (log["closed"] + done)[-5000:]
    return newly


def flat(sg, name="base"):
    r = res_of(sg, name)
    if r is None:
        return None
    return {"sym": sg["sym"], "tf": sg["tf"], "side": sg["side"], "score": sg["score"],
            "reason": r["reason"], "net": r["net"], "r": r["r"],
            "closed_at": r.get("t") or sg.get("closed_at", "")}


def stats_line(label, items):
    n = len(items)
    if n == 0:
        return f"{label}: keine"
    z = sum(1 for x in items if x["reason"] == "ziel")
    st = sum(1 for x in items if x["reason"] == "stop")
    wins = sum(1 for x in items if x["net"] > 0)
    avg_net = 100 * sum(x["net"] for x in items) / n
    avg_r = sum(x["r"] for x in items) / n
    warn = " ⚠️" if n < 30 else ""
    return (f"{label}: {n} | Ziel {z} / Stop {st} / Zeit {n - z - st} | "
            f"im Plus {100 * wins / n:.0f}% | Ø {avg_net:+.2f}% | Ø {avg_r:+.2f}R{warn}")


def build_report(log):
    allsig = log["closed"] + log["open"]
    items = [x for x in (flat(sg) for sg in allsig) if x]
    n_open = sum(1 for sg in allsig if res_of(sg) is None)
    week_ago = (datetime.now(timezone.utc) - timedelta(days=7)).isoformat(timespec="minutes")
    lines = [f"📈 Signal-Auswertung ({datetime.now(timezone.utc):%d.%m.%Y})",
             f"Abgeschlossen: {len(items)} | Noch offen: {n_open}", "",
             stats_line("Gesamt", items),
             stats_line("Letzte 7 Tage", [x for x in items if x["closed_at"] >= week_ago]), "",
             "Nach Gruppe:"]
    groups = {}
    for x in items:
        cls = "Krypto" if x["sym"].endswith("-EUR") else "Aktien"
        groups.setdefault((cls, x["tf"], x["side"]), []).append(x)
    for key in sorted(groups):
        lines.append(stats_line(" ".join(key), groups[key]))
    lines += ["", "Nach Score:",
              stats_line("Score 3", [x for x in items if x["score"] == 3]),
              stats_line("Score ≥4", [x for x in items if x["score"] >= 4]), ""]

    # Varianten-Vergleich: nur Signale, bei denen ALLE Varianten beendet sind (gleiche Basis)
    # nur Signale, deren Zeitlimit abgelaufen ist (sonst sind schnelle Ausreißer überrepräsentiert)
    full = [sg for sg in log["closed"] if sg.get("aged") and sg.get("res") and all(v in sg["res"] for v in VARIANTS)]
    names = {"base": f"Basis (Stop {ATR_STOP:g} / Ziel {ATR_TARGET:g} ATR)", "2/4": "Weiter (Stop 2 / Ziel 4 ATR)",
             "3/6": "Sehr weit (Stop 3 / Ziel 6 ATR)", "mirror": "Spiegel (Gegenrichtung)"}
    lines.append(f"Varianten-Vergleich ({len(full)} Signale, Zeitlimit abgelaufen):")
    if not full:
        lines.append("noch keine")
    for title, flt in (("Alle", lambda sg: True), ("Aktien", lambda sg: not sg["sym"].endswith("-EUR")),
                       ("Krypto", lambda sg: sg["sym"].endswith("-EUR"))):
        sub = [sg for sg in full if flt(sg)]
        if not sub:
            continue
        lines.append(f"-- {title} ({len(sub)}) --")
        for v in VARIANTS:
            lines.append(stats_line(names[v], [flat(sg, v) for sg in sub]))
    lines += ["", f"⚠️ = unter 30 Signale, kaum aussagekräftig. Ergebnisse nach geschätzten Gebühren "
              f"({FEE_STOCK * 100:.2f} % Aktien / {FEE_CRYPTO * 100:.2f} % Krypto pro Order). "
              f"Ø R = Ergebnis in Vielfachen des Risikos (über 0 = profitabel). "
              f"Spiegel = dieselben Signale in Gegenrichtung: ähnlich schlecht wie die Basis heißt, "
              f"die Signalrichtung hat keinen Vorteil. Varianten gibt es nur für Signale, die beim Einbau noch offen waren oder danach kamen. Keine Anlageberatung."]
    return "\n".join(lines)


def send_chunks(text):
    chunk = ""
    for line in text.split("\n"):
        if len(chunk) + len(line) + 1 > 3500:
            send(chunk); chunk = ""
        chunk += line + "\n"
    if chunk.strip():
        send(chunk)


def detect_outlier(df, stock, min_move):
    """Sucht eine ungewöhnlich starke Bewegung mit hohem Volumen in den letzten Kerzen (nur abgeschlossene)."""
    bars = df.iloc[:-1]
    if len(bars) < ALERT_BARS + 120:
        return None
    w = bars.iloc[-ALERT_BARS:]
    if stock:                                   # Aktien: Übernacht-Lücken nicht mitrechnen
        w = w[w.index.date == w.index[-1].date()]
    if len(w) < 2:
        return None
    last = w.index[-1]
    last = last.tz_localize("UTC") if last.tzinfo is None else last
    if datetime.now(timezone.utc) - last.to_pydatetime() > timedelta(minutes=ALERT_MAX_AGE_MIN):
        return None                             # veraltet (Markt geschlossen)
    hist = bars.iloc[:-ALERT_BARS].iloc[-400:]
    body = hist["Close"] / hist["Open"] - 1
    g_var, g_vol = body.var(), hist["Volume"].mean()
    if stock:                                   # Tageszeit-Muster berücksichtigen (Eröffnung/Schluss sind lebhafter)
        var_t = body.groupby(hist.index.time).var()
        vol_t = hist["Volume"].groupby(hist.index.time).mean()
        var_w = sum(v if pd.notna(v) else g_var for v in (var_t.get(t, g_var) for t in w.index.time))
        exp_vol = sum(vol_t.get(t, g_vol) for t in w.index.time)
    else:
        var_w, exp_vol = g_var * len(w), g_vol * len(w)
    if not (var_w > 0 and exp_vol > 0):
        return None
    ret = float(w["Close"].iloc[-1] / w["Open"].iloc[0] - 1)
    z = ret / (var_w ** 0.5)
    vr = float(w["Volume"].sum() / exp_vol)
    if abs(z) < ALERT_Z or vr < ALERT_VOL or abs(ret) < min_move:
        return None
    return {"dir": "up" if ret > 0 else "down", "ret": ret, "z": float(z), "vr": vr,
            "price": float(w["Close"].iloc[-1]), "candle": str(last)}


def headlines(sym, crypto=False, n=2):
    """Bis zu n aktuelle Schlagzeilen aus freien RSS-Feeds. Reiner Text, wird nur angezeigt."""
    try:
        if crypto:
            url = "https://news.google.com/rss/search?q=" + quote(sym.replace("-EUR", "") + " crypto when:1d") + "&hl=en-US&gl=US&ceid=US:en"
        else:
            url = f"https://feeds.finance.yahoo.com/rss/2.0/headline?s={quote(sym)}&region=US&lang=en-US"
        r = requests.get(url, timeout=15, headers={"User-Agent": "Mozilla/5.0"})
        items = re.findall(r"<item>.*?<title>(.*?)</title>", r.text, re.S)
        out = []
        for t in items[:n]:
            t = re.sub(r"<!\[CDATA\[|\]\]>", "", t)
            t = html.unescape(re.sub(r"<[^>]+>", "", t)).strip()
            if t:
                out.append(t[:110])
        return out
    except Exception:
        return []


def _alert_msg(o):
    crypto = o["kind"] == "crypto"
    cur = "€" if crypto else "$"
    arrow = "↑" if o["dir"] == "up" else "↓"
    d = 2 if o["price"] >= 10 else 4
    lines = [f"⚡ Ausreißer: {o['sym']} ({'Krypto' if crypto else 'Aktie'}) {arrow} {100 * o['ret']:+.1f}% in {ALERT_BARS * 15} Min",
             f"Stärke: {abs(o['z']):.1f} Sigma | Volumen {o['vr']:.1f}x üblich | Preis {o['price']:.{d}f} {cur}"]
    hl = headlines(o["sym"], crypto)
    if hl:
        lines += ["Schlagzeilen:"] + ["• " + h for h in hl]
    else:
        lines.append("Keine Schlagzeile gefunden.")
    lines.append("Nur ein Hinweis, kein Handelssignal.")
    return "\n".join(lines)


def _cluster_msg(sub, sector, direction, members):
    arrow = "↑" if direction == "up" else "↓"
    members = sorted(members, key=lambda x: -abs(x["z"]))
    lines = [f"🏭 Sektor-Alarm: {sub} ({sector})",
             f"{len(members)} Aktien bewegen sich gleichzeitig {arrow}:"]
    for o in members[:8]:
        lines.append(f"• {o['sym']} {100 * o['ret']:+.1f}% ({abs(o['z']):.1f} Sigma, Vol {o['vr']:.1f}x)")
    for o in members[:2]:
        hl = headlines(o["sym"], False, 2)
        if hl:
            lines += [f"Schlagzeilen zu {o['sym']}:"] + ["• " + h for h in hl]
    lines.append("Nur ein Hinweis, kein Handelssignal.")
    return "\n".join(lines)


def update_alerts(log, data):
    """Misst, wie sich Alarme danach entwickelt haben (Einstieg 1 Kerze später, nach Gebühren)."""
    now = datetime.now(timezone.utc)
    still, done = [], []
    for a in log["alerts_open"]:
        if now - datetime.fromisoformat(a["t"]) > timedelta(days=4):
            continue
        df = data.get(a["sym"])
        if df is None or len(df) < 5:
            still.append(a); continue
        df = df.iloc[:-1]
        idx = df.index.tz_localize("UTC") if df.index.tz is None else df.index
        ts = pd.Timestamp(a["candle"])
        ts = ts.tz_localize("UTC") if ts.tzinfo is None else ts
        after = df[idx > ts]
        if len(after) < 2:
            still.append(a); continue
        if a["kind"] == "stock":                    # Aktien: Ausstieg spätestens zum Handelsschluss
            day = after[after.index.date == after.index[0].date()]
            ended = len(after) > len(day)
        else:
            day, ended = after, False
        n = len(day) - 1
        if n >= ALERT_H3:
            h1, h3 = ALERT_H1, ALERT_H3
        elif ended:
            h1, h3 = min(ALERT_H1, n), n
        else:
            still.append(a); continue
        if h3 < 1:
            continue                                # Einstieg zu spät am Tag, nicht auswertbar
        entry = float(day["Close"].iloc[0])
        sign = 1 if a["dir"] == "up" else -1
        fee = FEE_CRYPTO if a["kind"] == "crypto" else FEE_STOCK
        def rr(i):
            return round(sign * (float(day["Close"].iloc[i]) / entry - 1) - 2 * fee, 5)
        done.append({"id": a["id"], "sym": a["sym"], "kind": a["kind"], "dir": a["dir"],
                     "cluster": a["cluster"], "sent": a["sent"], "z": round(a["z"], 1),
                     "vr": round(a["vr"], 1), "t": a["t"], "r1": rr(h1), "r3": rr(h3)})
    log["alerts_open"] = still
    log["alerts_closed"] = (log["alerts_closed"] + done)[-4000:]
    return done


def run_alerts(stocks, crypto, log):
    d_stock = download(stocks, "15m", period=ALERT_PERIOD)
    d_crypto = fetch_bitvavo(crypto, "15m")
    data = {**d_stock, **d_crypto}
    print(f"[Alarm 15m] Daten für {len(d_stock)} Aktien und {len(d_crypto)} Coins")
    update_alerts(log, data)

    now = datetime.now(timezone.utc)
    known = {a["id"] for a in log["alerts_open"] + log["alerts_closed"]}
    found = []
    for kind, d in (("stock", d_stock), ("crypto", d_crypto)):
        for sym, df in d.items():
            try:
                o = detect_outlier(df, kind == "stock", ALERT_MIN_MOVE[kind])
            except Exception:
                continue
            if not o:
                continue
            o.update(sym=sym, kind=kind, id=f"{sym}|{o['candle']}", cluster=False, sent=False)
            if o["id"] in known:
                continue
            la = log["alert_last"].get(sym)
            if la and now - datetime.fromisoformat(la) < timedelta(hours=ALERT_COOLDOWN_H):
                continue
            found.append(o)
    print(f"{len(found)} neue Ausreißer")
    if not found:
        return

    groups = {}
    for o in found:
        if o["kind"] == "stock" and o["sym"] in SECTOR_MAP:
            groups.setdefault((SECTOR_MAP[o["sym"]], o["dir"]), []).append(o)
    msgs = 0
    for ((sector, sub), direction), members in groups.items():
        if len(members) >= SECTOR_MIN and msgs < MAX_ALERT_MSGS:
            send(_cluster_msg(sub, sector, direction, members))
            msgs += 1
            for o in members:
                o["cluster"] = o["sent"] = True
    for o in sorted(found, key=lambda x: -abs(x["z"])):
        if not o["sent"] and msgs < MAX_ALERT_MSGS:
            send(_alert_msg(o))
            msgs += 1
            o["sent"] = True

    stamp = now.isoformat(timespec="minutes")
    for o in found:
        log["alerts_open"].append({"id": o["id"], "sym": o["sym"], "kind": o["kind"], "dir": o["dir"],
                                   "z": o["z"], "vr": o["vr"], "ret": o["ret"], "candle": o["candle"],
                                   "cluster": o["cluster"], "sent": o["sent"], "t": stamp})
        log["alert_last"][o["sym"]] = stamp
        print("Alarm:", o["sym"], o["dir"], f"{o['z']:.1f}σ", "Cluster" if o["cluster"] else "")


def alert_stats(label, items):
    n = len(items)
    if n == 0:
        return f"{label}: noch keine"
    a1 = 100 * sum(x["r1"] for x in items) / n
    a3 = 100 * sum(x["r3"] for x in items) / n
    p1 = 100 * sum(1 for x in items if x["r1"] > 0) / n
    p3 = 100 * sum(1 for x in items if x["r3"] > 0) / n
    return (f"{label}: {n} | nach 1h Ø {a1:+.2f}% (im Plus {p1:.0f}%) | "
            f"nach 3h Ø {a3:+.2f}% (im Plus {p3:.0f}%){' ⚠️' if n < 30 else ''}")


def build_alert_report(log):
    closed = log["alerts_closed"]
    if not closed and not log["alerts_open"]:
        return ""
    lines = [f"⚡ Ausreißer-Auswertung ({datetime.now(timezone.utc):%d.%m.%Y})",
             f"Ausgewertet: {len(closed)} | Noch offen: {len(log['alerts_open'])}", "",
             "Positiv = die Bewegung setzte sich fort, negativ = sie kehrte um (nach Gebühren):"]
    for kind, cl, name in (("stock", False, "Aktien einzeln"), ("stock", True, "Aktien im Sektor-Cluster"), ("crypto", False, "Krypto")):
        for d, arrow in (("up", "↑"), ("down", "↓")):
            items = [x for x in closed if x["kind"] == kind and x["cluster"] == cl and x["dir"] == d]
            lines.append(alert_stats(f"{name} {arrow}", items))
    lines += ["", f"Einstieg wird eine Kerze (15 Min) nach dem Alarm angenommen, nach 1h = {ALERT_H1} Kerzen, nach 3h = {ALERT_H3} Kerzen. "
              f"Bei Aktien endet die Messung spätestens zum Handelsschluss. Gebühren: {FEE_STOCK * 100:.2f}% Aktien / {FEE_CRYPTO * 100:.2f}% Krypto pro Order. "
              "⚠️ = unter 30 Alarme, kaum aussagekräftig. Keine Anlageberatung."]
    return "\n".join(lines)


def main():
    if os.environ.get("TEST_MESSAGE"):
        send("✅ Signalbot läuft und ist mit Telegram verbunden.")
        return
    state = json.loads(STATE_FILE.read_text()) if STATE_FILE.exists() else {}
    log = load_log()

    if os.environ.get("REPORT_NOW"):
        send_chunks(build_report(log))
        if build_alert_report(log):
            send_chunks(build_alert_report(log))
        return

    stocks = list(dict.fromkeys(get_sp500() + EXTRA_STOCKS))
    crypto = get_top_crypto()

    found = []
    jobs = [(tf, "stocks") for tf in STOCK_TF] + [(tf, "crypto") for tf in CRYPTO_TF]
    cache = {}

    def get_data(kind, tf):
        if (kind, tf) not in cache:
            cache[(kind, tf)] = download(stocks, tf) if kind == "stocks" else fetch_bitvavo(crypto, tf)
        return cache[(kind, tf)]

    for tf, kind in jobs:
        data = get_data(kind, tf)
        total = len(stocks) if kind == "stocks" else len(crypto)
        print(f"[{kind} {tf}] Daten für {len(data)} von {total} Symbolen erhalten")

        htf_tf = (HTF_STOCK if kind == "stocks" else HTF_CRYPTO).get(tf) if HTF_FILTER else None
        htf = trend_map(get_data(kind, htf_tf)) if htf_tf else {}
        if htf_tf:
            print(f"  Trendfilter {htf_tf}: {len(htf)} Symbole")

        btc_down = False
        if kind == "crypto" and BTC_FILTER and "BTC-EUR" in data:
            try:
                b = add_indicators(data["BTC-EUR"].copy()).iloc[-2]
                btc_down = bool(b.Close < b.ema200 and b.ema50 < b.ema200)
                print(f"BTC-Trend ({tf}): {'Abwärtstrend, Altcoin-LONGs gefiltert' if btc_down else 'kein Abwärtstrend'}")
            except Exception as e:
                print("BTC-Filter nicht berechenbar:", e)

        for sym, df in data.items():
            try:
                sig = evaluate(add_indicators(df))
            except Exception as e:
                print(sym, tf, "Fehler:", e); continue
            if not sig:
                continue
            is_crypto = sym.endswith("-EUR")
            if sig["side"] == "SHORT" and not (SHORTS_CRYPTO if is_crypto else SHORTS_STOCKS):
                continue
            if btc_down and sig["side"] == "LONG" and sym != "BTC-EUR":
                continue
            t = htf.get(sym)
            if t:
                if (sig["side"] == "LONG") != (t == "up"):
                    continue                          # gegen den höheren Trend
                sig["why"].append(f"Höherer Trend ({htf_tf}): {'aufwärts' if t == 'up' else 'abwärts'}")
            if state.get(f"{sym}|{tf}") == f"{sig['side']}@{sig['candle']}":
                continue
            found.append((sym, tf, sig))

    for c in update_open(log, cache):
        b = c["res"]["base"]
        print("Signal beendet:", c["sym"], c["tf"], c["side"], b["reason"], f"{100 * b['net']:+.2f}%")
        if NOTIFY_CLOSED:
            send(f"{'✅' if b['net'] > 0 else '❌'} {c['sym']} {c['tf']} {c['side']} beendet: {b['reason']} ({100 * b['net']:+.2f}% nach Gebühren)")

    if not SWING_SIGNALS:
        found = []
    found.sort(key=lambda x: x[2]["score"], reverse=True)
    print(f"{len(found)} neue Signale, sende die besten {min(len(found), MAX_SIGNALS)}")
    for sym, tf, sig in found[:MAX_SIGNALS]:
        send(fmt(sym, sig, tf))
        state[f"{sym}|{tf}"] = f"{sig['side']}@{sig['candle']}"
        print("Signal:", sym, tf, sig["side"], sig["score"])
        sid = f"{sym}|{tf}|{sig['side']}|{sig['candle']}"
        if not any(x.get("id") == sid for x in log["open"] + log["closed"]):
            log["open"].append({"id": sid, "sym": sym, "tf": tf, "side": sig["side"], "score": sig["score"],
                                "entry": sig["price"], "stop": sig["stop"], "target": sig["target"],
                                "risk": abs(sig["price"] - sig["stop"]) / sig["price"],
                                "atr": abs(sig["price"] - sig["stop"]) / ATR_STOP, "res": {},
                                "candle": sig["candle"],
                                "sent_at": datetime.now(timezone.utc).isoformat(timespec="minutes")})

    if ALERTS:
        try:
            run_alerts(stocks, crypto, log)
        except Exception as e:
            print("Alarm-Modul Fehler:", e)

    today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    if datetime.now(timezone.utc).hour >= REPORT_HOUR_UTC and log["last_report"] != today:
        send_chunks(build_report(log))
        if build_alert_report(log):
            send_chunks(build_alert_report(log))
        log["last_report"] = today

    STATE_FILE.write_text(json.dumps(state, indent=1))
    LOG_FILE.write_text(json.dumps(log, separators=(",", ":")))


if __name__ == "__main__":
    sys.exit(main())
