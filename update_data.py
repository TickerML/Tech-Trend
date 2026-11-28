import json
import os
from datetime import datetime
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import requests
import yfinance as yf

# Built-in fallback list of Nasdaq-100 constituents in case Wikipedia fetch fails
FALLBACK_NDX = [
    "AAPL", "MSFT", "NVDA", "AMZN", "META", "AVGO", "GOOGL", "GOOG", "TSLA", "COST",
    "NFLX", "AMD", "TMUS", "PEP", "LIN", "CSCO", "ADBE", "TXN", "QCOM", "INTU",
    "AMGN", "ISRG", "BKNG", "HON", "CMCSA", "AMAT", "VRTX", "MU", "ADP", "PANW",
    "ADI", "SBUX", "GILD", "MELI", "LRCX", "KLAC", "INTC", "MDLZ", "CTAS", "SNPS",
    "CDNS", "PYPL", "REGN", "CRWD", "MAR", "ORLY", "CSX", "ASML", "CEG", "NXPI",
    "ABNB", "FTNT", "ROP", "PCAR", "ADSK", "AEP", "CPRT", "MNST", "PAYX", "WDAY",
    "KDP", "ROST", "MRVL", "CHTR", "FANG", "DASH", "ODFL", "FAST", "EXC", "KHC",
    "EA", "VRSK", "CTSH", "XEL", "GEHC", "DDOG", "CCEP", "IDXX", "LULU", "BKR",
    "CSGP", "TEAM", "TTD", "ANSS", "ON", "ZS", "DXCM", "CDW", "GFS", "MDB",
    "BIIB", "ARM", "APP", "PLTR", "MSTR", "AXON", "LIN", "PDD", "AZN", "TTWO"
]


def get_ndx_tickers() -> list[str]:
    """Fetch current Nasdaq-100 tickers from Wikipedia, with safe fallback."""
    try:
        headers = {"User-Agent": "Mozilla/5.0"}
        resp = requests.get(
            "https://en.wikipedia.org/wiki/Nasdaq-100", headers=headers, timeout=15
        )
        tables = pd.read_html(resp.text)
        for tbl in tables:
            for col in ("Ticker", "Symbol"):
                if col in tbl.columns:
                    tickers = [
                        str(t).strip().replace(".", "-")
                        for t in tbl[col].dropna().tolist()
                    ]
                    if len(tickers) >= 90:
                        return list(dict.fromkeys(tickers))
    except Exception as e:
        print(f"[WARN] Wikipedia NDX fetch failed, using fallback list: {e}")
    return list(dict.fromkeys(FALLBACK_NDX))


def calc_ema(series: pd.Series, span: int) -> float:
    return float(series.ewm(span=span, adjust=False).mean().iloc[-1])


def calc_wilder_rsi(series: pd.Series, period: int = 14) -> float:
    delta = series.diff()
    gain = delta.clip(lower=0.0)
    loss = -delta.clip(upper=0.0)
    avg_gain = gain.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    rsi = 100.0 - (100.0 / (1.0 + rs))
    val = rsi.iloc[-1]
    return round(float(val), 2) if pd.notna(val) else 50.0


def get_premarket_price(symbol: str) -> float | None:
    """Attempt to read live pre-market price for pre-open runs."""
    try:
        tk = yf.Ticker(symbol)
        info = tk.info or {}
        pm = info.get("preMarketPrice")
        if pm and float(pm) > 0:
            return round(float(pm), 2)
    except Exception:
        pass
    return None


def get_etf_metrics(symbol: str, is_pre_open: bool = False) -> dict:
    df = yf.download(symbol, period="2y", interval="1d", progress=False, auto_adjust=True)
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    close = df["Close"].dropna()

    last_close = float(close.iloc[-1])
    prev_close = float(close.iloc[-2])
    # ~21 trading days = 1 month
    month_ago = float(close.iloc[-22]) if len(close) >= 22 else float(close.iloc[0])

    display_price = last_close
    if is_pre_open:
        pm_price = get_premarket_price(symbol)
        if pm_price is not None:
            display_price = pm_price

    day_chg_pct = ((display_price - prev_close) / prev_close) * 100.0
    m1_chg_pct = ((display_price - month_ago) / month_ago) * 100.0

    return {
        "price": round(display_price, 2),
        "close": round(last_close, 2),
        "change_pct": round(day_chg_pct, 2),
        "return_1m": round(m1_chg_pct, 2),
        "ema50": round(calc_ema(close, 50), 2),
        "ema100": round(calc_ema(close, 100), 2),
        "ema200": round(calc_ema(close, 200), 2),
        "rsi14": calc_wilder_rsi(close, 14),
    }


def get_vol_index(symbol: str) -> dict:
    """Fetch daily close & daily % change for ^VXN or ^VIX."""
    try:
        df = yf.download(symbol, period="10d", interval="1d", progress=False, auto_adjust=False)
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
        close = df["Close"].dropna()
        val = float(close.iloc[-1])
        prev = float(close.iloc[-2])
        chg_pct = ((val - prev) / prev) * 100.0
        return {"value": round(val, 2), "change_pct": round(chg_pct, 2)}
    except Exception as e:
        print(f"[WARN] Failed to fetch {symbol}: {e}")
        return {"value": None, "change_pct": 0.0}


def get_fear_and_greed() -> dict:
    """Fetch CNN Fear & Greed Index from CNN's public JSON endpoint."""
    url = "https://production.dataviz.cnn.io/index/fearandgreed/graphdata"
    headers = {
        "User-Agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
            "AppleWebKit/537.36 (KHTML, like Gecko) "
            "Chrome/128.0.0.0 Safari/537.36"
        ),
        "Accept": "application/json",
    }
    try:
        resp = requests.get(url, headers=headers, timeout=15)
        resp.raise_for_status()
        fg = resp.json().get("fear_and_greed", {})
        score = round(float(fg.get("score", 50)))
        rating = str(fg.get("rating", "neutral")).lower()
        return {"score": score, "rating": rating}
    except Exception as e:
        print(f"[WARN] CNN Fear & Greed fetch failed: {e}")
        # Keep previous score if data.json already exists
        if os.path.exists("data.json"):
            try:
                with open("data.json", "r", encoding="utf-8") as f:
                    old = json.load(f)
                if "fear_greed" in old:
                    return old["fear_greed"]
            except Exception:
                pass
        return {"score": 50, "rating": "neutral"}


def get_ndx_breadth(tickers: list[str]) -> dict:
    """Calculate % of Nasdaq-100 stocks above 50, 100, and 200-day EMA."""
    df = yf.download(
        tickers,
        period="2y",
        interval="1d",
        group_by="ticker",
        progress=False,
        auto_adjust=True,
        threads=True,
    )

    above_50 = above_100 = above_200 = valid = 0
    for tk in tickers:
        try:
            series = df[tk]["Close"].dropna() if tk in df.columns.get_level_values(0) else pd.Series(dtype=float)
            if len(series) < 200:
                continue
            price = float(series.iloc[-1])
            ema50 = calc_ema(series, 50)
            ema100 = calc_ema(series, 100)
            ema200 = calc_ema(series, 200)
            valid += 1
            if price > ema50:
                above_50 += 1
            if price > ema100:
                above_100 += 1
            if price > ema200:
                above_200 += 1
        except Exception:
            continue

    if valid == 0:
        return {"ema50": 0.0, "ema100": 0.0, "ema200": 0.0, "sample_size": 0}

    return {
        "ema50": round((above_50 / valid) * 100.0, 1),
        "ema100": round((above_100 / valid) * 100.0, 1),
        "ema200": round((above_200 / valid) * 100.0, 1),
        "sample_size": valid,
    }


def main():
    now_et = datetime.now(ZoneInfo("America/New_York"))
    now_hkt = datetime.now(ZoneInfo("Asia/Hong_Kong"))

    # Pre-open window: before 9:30 AM ET (covers 20:00 HKT = 7:00 AM EST / 8:00 AM EDT)
    is_pre_open = (now_et.hour < 9) or (now_et.hour == 9 and now_et.minute < 30)
    session_type = "pre_open" if is_pre_open else "post_close"

    print(f"[INFO] Running update ({session_type}) at {now_hkt.strftime('%Y-%m-%d %H:%M HKT')}")

    tickers = get_ndx_tickers()
    payload = {
        "session_type": session_type,
        "updated_et": now_et.strftime("%b %d, %Y · %I:%M %p ET"),
        "updated_hkt": now_hkt.strftime("%b %d, %Y · %H:%M HKT"),
        "qqq": get_etf_metrics("QQQ", is_pre_open=is_pre_open),
        "tqqq": get_etf_metrics("TQQQ", is_pre_open=is_pre_open),
        "qqqe": get_etf_metrics("QQQE", is_pre_open=is_pre_open),
        "iwm": get_etf_metrics("IWM", is_pre_open=is_pre_open),
        "vxn": get_vol_index("^VXN"),
        "vix": get_vol_index("^VIX"),
        "breadth": get_ndx_breadth(tickers),
        "fear_greed": get_fear_and_greed(),
    }

    with open("data.json", "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    print("[OK] data.json updated successfully.")


if __name__ == "__main__":
    main()
