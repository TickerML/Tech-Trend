import io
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
    "BIIB", "ARM", "APP", "PLTR", "MSTR", "AXON", "PDD", "AZN", "TTWO", "SHOP"
]


def detect_market_session(now_et: datetime) -> str:
    """
    Classify current US market session in ET:
    - pre_market  : Mon–Fri 04:00–09:29 ET
    - regular     : Mon–Fri 09:30–15:59 ET
    - after_hours : Mon–Fri 16:00–19:59 ET
    - overnight   : Sun 18:00–23:59 ET, Mon–Thu 20:00–23:59 ET, Mon–Fri 00:00–03:59 ET
    - closed      : Fri 20:00 ET – Sun 17:59 ET
    """
    wd = now_et.weekday()  # 0=Mon ... 4=Fri, 5=Sat, 6=Sun
    mins = now_et.hour * 60 + now_et.minute

    if wd == 5:  # Saturday
        return "closed"
    if wd == 6:  # Sunday (CME Globex opens 18:00 ET)
        return "overnight" if mins >= 18 * 60 else "closed"
    if wd == 4 and mins >= 20 * 60:  # Friday after 20:00 ET
        return "closed"

    if 4 * 60 <= mins < 9 * 60 + 30:
        return "pre_market"
    if 9 * 60 + 30 <= mins < 16 * 60:
        return "regular"
    if 16 * 60 <= mins < 20 * 60:
        return "after_hours"
    return "overnight"


def get_ndx_tickers() -> list[str]:
    """Fetch current Nasdaq-100 tickers from Wikipedia, with safe fallback."""
    try:
        headers = {"User-Agent": "Mozilla/5.0"}
        resp = requests.get(
            "https://en.wikipedia.org/wiki/Nasdaq-100", headers=headers, timeout=15
        )
        tables = pd.read_html(io.StringIO(resp.text))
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


def calc_hv30(series: pd.Series) -> float:
    """Calculate 30-trading-day annualized historical volatility (%)."""
    log_ret = np.log(series / series.shift(1)).dropna()
    if len(log_ret) < 5:
        return 0.0
    hv30 = float(log_ret.tail(30).std() * np.sqrt(252) * 100.0)
    return round(hv30, 2)


def get_latest_extended_price(symbol: str) -> float | None:
    """Fetch latest 5m price including pre-market and after-hours."""
    try:
        df_5m = yf.download(
            symbol, period="5d", interval="5m", prepost=True, progress=False, auto_adjust=True
        )
        if isinstance(df_5m.columns, pd.MultiIndex):
            df_5m.columns = df_5m.columns.get_level_values(0)
        close_5m = df_5m["Close"].dropna()
        if not close_5m.empty:
            return round(float(close_5m.iloc[-1]), 2)
    except Exception as e:
        print(f"[WARN] 5m extended price fetch failed for {symbol}: {e}")
    return None


def get_etf_metrics(symbol: str, session_type: str) -> dict:
    df = yf.download(symbol, period="2y", interval="1d", progress=False, auto_adjust=True)
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    close = df["Close"].dropna()

    last_close = float(close.iloc[-1])
    prev_close = float(close.iloc[-2])
    month_ago = float(close.iloc[-22]) if len(close) >= 22 else float(close.iloc[0])

    display_price = last_close
    if session_type in ("pre_market", "regular", "after_hours"):
        ext_price = get_latest_extended_price(symbol)
        if ext_price is not None:
            display_price = ext_price

    # Reference close: during regular session compare vs prior day's close;
    # during pre/after-hours compare vs latest regular close
    ref_close = prev_close if session_type == "regular" else last_close
    day_chg_pct = ((display_price - ref_close) / ref_close) * 100.0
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
        "hv30": calc_hv30(close),
    }


def get_nq_futures_aligned() -> dict:
    """
    Fetch E-mini Nasdaq-100 futures (NQ=F) 5m data and anchor % change
    to QQQ's actual last regular-session bar (handles both 16:00 ET closes
    and 13:00 ET holiday early closes automatically).
    """
    try:
        # 1. Get QQQ's latest regular-session 5m bar timestamp
        qqq_reg = yf.download("QQQ", period="5d", interval="5m", prepost=False, progress=False)
        if isinstance(qqq_reg.columns, pd.MultiIndex):
            qqq_reg.columns = qqq_reg.columns.get_level_values(0)
        qqq_reg = qqq_reg.dropna(subset=["Close"])
        if qqq_reg.index.tz is None:
            qqq_reg.index = qqq_reg.index.tz_localize("UTC").tz_convert("America/New_York")
        else:
            qqq_reg.index = qqq_reg.index.tz_convert("America/New_York")
        last_qqq_bar_ts = qqq_reg.index[-1]

        # 2. Fetch NQ=F 5m bars and align to that exact timestamp (or nearest prior bar)
        df = yf.download("NQ=F", period="5d", interval="5m", progress=False)
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
        df = df.dropna(subset=["Close"])
        if df.empty:
            raise ValueError("Empty NQ=F dataframe")

        if df.index.tz is None:
            df.index = df.index.tz_localize("UTC").tz_convert("America/New_York")
        else:
            df.index = df.index.tz_convert("America/New_York")

        latest_price = float(df["Close"].iloc[-1])

        anchor_bars = df[df.index <= last_qqq_bar_ts]
        if not anchor_bars.empty:
            anchor_price = float(anchor_bars["Close"].iloc[-1])
        else:
            anchor_price = float(df["Close"].iloc[0])

        chg_pct = ((latest_price - anchor_price) / anchor_price) * 100.0
        return {
            "price": round(latest_price, 2),
            "anchor_1600_et": round(anchor_price, 2),
            "change_pct": round(chg_pct, 2),
        }
    except Exception as e:
        print(f"[WARN] Failed to fetch NQ=F: {e}")
        return {"price": None, "anchor_1600_et": None, "change_pct": 0.0}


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
    level0 = df.columns.get_level_values(0) if isinstance(df.columns, pd.MultiIndex) else []

    for tk in tickers:
        try:
            series = df[tk]["Close"].dropna() if tk in level0 else pd.Series(dtype=float)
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


def fetch_fred_series(series_id: str) -> pd.Series:
    """Fetch daily CSV series from FRED without an API key."""
    url = f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={series_id}"
    resp = requests.get(url, timeout=15)
    resp.raise_for_status()
    df = pd.read_csv(io.StringIO(resp.text))
    df.columns = ["date", "value"]
    df["value"] = pd.to_numeric(df["value"], errors="coerce")
    df = df.dropna().set_index("date")
    return df["value"]


def calc_rolling_zscore(series: pd.Series, window: int = 252) -> tuple[float, float]:
    """Return (latest_value, rolling_zscore) over a 252-day window."""
    if len(series) < window:
        window = max(20, len(series))
    rolling_mean = float(series.rolling(window=window).mean().iloc[-1])
    rolling_std = float(series.rolling(window=window).std().iloc[-1])
    latest = float(series.iloc[-1])
    z = (latest - rolling_mean) / rolling_std if rolling_std > 0 else 0.0
    return round(latest, 4), round(z, 2)


def get_credit_stress_zscore() -> dict:
    """Combine FRED IG/HY OAS with yfinance IEF/LQD ratio into a composite Z-Score."""
    result = {
        "ig_oas": None,
        "ig_oas_z": 0.0,
        "hy_oas": None,
        "hy_oas_z": 0.0,
        "ig_proxy_ratio": None,
        "ig_proxy_z": 0.0,
        "composite_z": 0.0,
        "regime": "NORMAL",
        "alert_2sigma": False,
    }

    try:
        ig_s = fetch_fred_series("BAMLC0A0CM")
        hy_s = fetch_fred_series("BAMLH0A0HYM2")
        result["ig_oas"], result["ig_oas_z"] = calc_rolling_zscore(ig_s, 252)
        result["hy_oas"], result["hy_oas_z"] = calc_rolling_zscore(hy_s, 252)
    except Exception as e:
        print(f"[WARN] FRED credit OAS fetch failed: {e}")

    try:
        df = yf.download(
            ["IEF", "LQD"], period="2y", interval="1d", progress=False, auto_adjust=True
        )["Close"].dropna()
        ratio = df["IEF"] / df["LQD"]
        result["ig_proxy_ratio"], result["ig_proxy_z"] = calc_rolling_zscore(ratio, 252)
    except Exception as e:
        print(f"[WARN] yfinance IEF/LQD credit proxy failed: {e}")

    comp_z = round(
        0.50 * result["ig_oas_z"]
        + 0.30 * result["ig_proxy_z"]
        + 0.20 * result["hy_oas_z"],
        2,
    )
    result["composite_z"] = comp_z
    result["alert_2sigma"] = comp_z >= 2.0

    if comp_z >= 2.0:
        result["regime"] = "STRESS_2SIGMA"
    elif comp_z >= 1.0:
        result["regime"] = "WIDENING_CAUTION"
    else:
        result["regime"] = "NORMAL"

    return result


def build_strategy_signals(qqq: dict, vxn: dict, breadth: dict, credit: dict) -> dict:
    """Compute IV - HV30 regime and Credit x Breadth Resonance status."""
    iv_val = float(vxn.get("value") or 0.0)
    hv_val = float(qqq.get("hv30") or 0.0)
    iv_hv_spread = round(iv_val - hv_val, 2)

    if iv_hv_spread < 0:
        vol_regime = "CHEAP_IV"
    elif iv_hv_spread <= 5.0:
        vol_regime = "FAIR_IV"
    else:
        vol_regime = "EXPENSIVE_IV"

    comp_z = float(credit.get("composite_z", 0.0))
    ema50_breadth = float(breadth.get("ema50", 0.0))

    credit_ok = comp_z < 1.0
    breadth_ok = ema50_breadth >= 50.0

    if credit_ok and breadth_ok:
        hedge_status = "RESONANCE_GO"
    elif credit.get("alert_2sigma"):
        hedge_status = "HEDGE_ACTIVE"
    else:
        hedge_status = "WATCHING"

    return {
        "iv_val": iv_val,
        "hv30": hv_val,
        "iv_hv_spread": iv_hv_spread,
        "vol_regime": vol_regime,
        "credit_z": comp_z,
        "credit_ok": credit_ok,
        "breadth_ok": breadth_ok,
        "hedge_status": hedge_status,
    }


def main():
    now_et = datetime.now(ZoneInfo("America/New_York"))
    now_hkt = datetime.now(ZoneInfo("Asia/Hong_Kong"))
    session_type = detect_market_session(now_et)

    print(f"[INFO] Running update ({session_type}) at {now_hkt.strftime('%Y-%m-%d %H:%M HKT')}")

    tickers = get_ndx_tickers()
    qqq_data = get_etf_metrics("QQQ", session_type=session_type)
    tqqq_data = get_etf_metrics("TQQQ", session_type=session_type)
    qqqe_data = get_etf_metrics("QQQE", session_type=session_type)
    iwm_data = get_etf_metrics("IWM", session_type=session_type)
    nq_futures = get_nq_futures_aligned()
    vxn_data = get_vol_index("^VXN")
    vix_data = get_vol_index("^VIX")
    breadth_data = get_ndx_breadth(tickers)
    fg_data = get_fear_and_greed()
    credit_data = get_credit_stress_zscore()
    strategy_data = build_strategy_signals(qqq_data, vxn_data, breadth_data, credit_data)

    payload = {
        "session_type": session_type,
        "updated_et": now_et.strftime("%b %d, %Y · %I:%M %p ET"),
        "updated_hkt": now_hkt.strftime("%b %d, %Y · %H:%M HKT"),
        "qqq": qqq_data,
        "tqqq": tqqq_data,
        "qqqe": qqqe_data,
        "iwm": iwm_data,
        "nq_futures": nq_futures,
        "vxn": vxn_data,
        "vix": vix_data,
        "breadth": breadth_data,
        "fear_greed": fg_data,
        "credit_stress": credit_data,
        "strategy_signals": strategy_data,
    }

    with open("data.json", "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    print("[OK] data.json updated successfully.")


if __name__ == "__main__":
    main()
