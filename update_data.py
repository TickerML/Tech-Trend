import json
from datetime import datetime
import pandas as pd
import yfinance as yf

# Core Nasdaq-100 constituents for EMA breadth calculation
NDX_TICKERS = [
    "AAPL", "ABNB", "ADBE", "ADI", "ADP", "ADSK", "AEP", "AMAT", "AMD", "AMGN",
    "AMZN", "APP", "ARM", "ASML", "AVGO", "AXON", "AZN", "BIIB", "BKNG", "BKR",
    "CCEP", "CDNS", "CDW", "CEG", "CHTR", "CMCSA", "COST", "CPRT", "CRWD", "CSCO",
    "CSGP", "CSX", "CTAS", "CTSH", "DASH", "DDOG", "DXCM", "EA", "EXC", "FANG",
    "FAST", "FTNT", "GEHC", "GFS", "GILD", "GOOG", "GOOGL", "HON", "IDXX", "INTC",
    "INTU", "ISRG", "KDP", "KHC", "KLAC", "LIN", "LRCX", "LULU", "MAR", "MCHP",
    "MDLZ", "MELI", "META", "MNST", "MRVL", "MSFT", "MSTR", "MU", "NFLX", "NVDA",
    "NXPI", "ODFL", "ON", "ORLY", "PANW", "PAYX", "PCAR", "PDD", "PEP", "PLTR",
    "PYPL", "QCOM", "REGN", "ROP", "ROST", "SBUX", "SHOP", "SNPS", "TEAM", "TMUS",
    "TSLA", "TTD", "TTWO", "TXN", "VRSK", "VRTX", "WBD", "WDAY", "XEL", "ZS"
]

def calc_rsi(series: pd.Series, period: int = 14) -> float:
    delta = series.diff()
    gain = delta.clip(lower=0.0)
    loss = -delta.clip(upper=0.0)
    avg_gain = gain.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0, pd.NA)
    rsi = 100 - (100 / (1 + rs))
    return float(rsi.iloc[-1])

def pct_return_1m(series: pd.Series, lookback: int = 21) -> float:
    s = series.dropna()
    if len(s) <= lookback:
        return 0.0
    return float(((s.iloc[-1] / s.iloc[-1 - lookback]) - 1.0) * 100.0)

def main():
    # 1. Fetch ETFs (QQQ, QQQE, IWM)
    etfs = yf.download(["QQQ", "QQQE", "IWM"], period="400d", auto_adjust=True, progress=False)["Close"]
    qqq = etfs["QQQ"].dropna()
    qqqe = etfs["QQQE"].dropna()
    iwm = etfs["IWM"].dropna()

    as_of_date = qqq.index[-1].strftime("%Y-%m-%d")
    qqq_price = float(qqq.iloc[-1])
    qqq_prev = float(qqq.iloc[-2])
    qqq_change_pct = ((qqq_price - qqq_prev) / qqq_prev) * 100.0

    ema50 = float(qqq.ewm(span=50, adjust=False).mean().iloc[-1])
    ema100 = float(qqq.ewm(span=100, adjust=False).mean().iloc[-1])
    ema200 = float(qqq.ewm(span=200, adjust=False).mean().iloc[-1])
    rsi14 = calc_rsi(qqq, 14)

    # 2. Fetch Nasdaq-100 constituents for EMA breadth
    ndx_data = yf.download(NDX_TICKERS, period="400d", auto_adjust=True, progress=False)["Close"]

    above_50 = 0
    above_100 = 0
    above_200 = 0
    valid_count = 0

    for ticker in ndx_data.columns:
        s = ndx_data[ticker].dropna()
        if len(s) < 200:
            continue
        valid_count += 1
        last_close = s.iloc[-1]
        if last_close > s.ewm(span=50, adjust=False).mean().iloc[-1]:
            above_50 += 1
        if last_close > s.ewm(span=100, adjust=False).mean().iloc[-1]:
            above_100 += 1
        if last_close > s.ewm(span=200, adjust=False).mean().iloc[-1]:
            above_200 += 1

    breadth50 = (above_50 / valid_count) * 100.0 if valid_count else 0.0
    breadth100 = (above_100 / valid_count) * 100.0 if valid_count else 0.0
    breadth200 = (above_200 / valid_count) * 100.0 if valid_count else 0.0

    payload = {
        "asOfDate": as_of_date,
        "updatedAtUTC": datetime.utcnow().strftime("%Y-%m-%dT%H:%M:%SZ"),
        "qqqPrice": round(qqq_price, 2),
        "qqqChangePct": round(qqq_change_pct, 2),
        "ema50": round(ema50, 2),
        "ema100": round(ema100, 2),
        "ema200": round(ema200, 2),
        "rsi14": round(rsi14, 1),
        "breadth50": round(breadth50, 1),
        "breadth100": round(breadth100, 1),
        "breadth200": round(breadth200, 1),
        "ret1mQQQ": round(pct_return_1m(qqq), 1),
        "ret1mQQQE": round(pct_return_1m(qqqe), 1),
        "ret1mIWM": round(pct_return_1m(iwm), 1),
    }

    with open("data.json", "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    print(f"Successfully updated data.json for {as_of_date} ({valid_count} NDX stocks analyzed).")

if __name__ == "__main__":
    main()
