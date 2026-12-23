import io
import json
import os
import random
import xml.etree.ElementTree as ET
from datetime import datetime
from urllib.parse import quote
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

# Pre-scripted bilingual wording bank exported to data.json for dashboard narratives
WORDING_BANK = {
    "us10y": {
        "HEADWIND": {
            "en": [
                "US 10Y yields are pushing higher, pressuring long-duration tech multiples.",
                "Rates are acting as a headwind—elevated 10Y yields cap Nasdaq-100 upside.",
                "Bond selloff (ZN=F lower) is lifting yields and tightening financial conditions for QQQ.",
                "Rising 10Y yields increase valuation drag; stay selective with 3x leverage."
            ],
            "zh": [
                "美債 10 年期殖利率走高，對長存續期科技股估值形成壓抑。",
                "利率面偏逆風：10 年債息攀升限制納指上行空間，宜控管 TQQQ 槓桿。",
                "美債期貨（ZN=F）走弱推升殖利率，對高估值科技權值股構成壓力。",
                "長端利率上行帶來估值折現壓力，短線追價需更加審慎。"
            ]
        },
        "TAILWIND": {
            "en": [
                "Falling 10Y yields provide a valuation tailwind for mega-cap tech.",
                "Treasury rally (ZN=F bid) is easing rate pressure across the Nasdaq-100.",
                "Lower long-end yields support multiple expansion and growth leadership.",
                "Rates are cooling off, creating a constructive backdrop for QQQ/TQQQ."
            ],
            "zh": [
                "10 年期美債殖利率回落，為超大型科技股提供估值順風。",
                "美債期貨（ZN=F）走強帶動債息下行，有效緩解納指利率壓力。",
                "長端利率降溫有利成長股估值擴張，支撐科技板塊表現。",
                "利率環境轉趨友善，有助於風險資產與槓桿科技部位延續動能。"
            ]
        },
        "CALM": {
            "en": [
                "US 10Y yields are steady—rates are neutral for tech direction today.",
                "Bond market is range-bound, leaving equities driven by earnings and breadth.",
                "Contained 10Y yield movement keeps duration risk in the background.",
                "Treasury yields are calm with no immediate macro shock to QQQ."
            ],
            "zh": [
                "10 年期美債殖利率平穩，利率面今日對科技股呈中性影響。",
                "債市維持區間整理，市場焦點回歸個股動能與市場寬度。",
                "長端債息波動收斂，暫無顯著估值壓縮風險。",
                "美債殖利率走勢溫和，未對納斯達克 100 造成額外宏觀干擾。"
            ]
        }
    },
    "usdjpy": {
        "UNWIND": {
            "en": [
                "Sharp Yen surge (USD/JPY drop) flags active carry-trade unwind risk.",
                "USD/JPY breakdown signals global liquidity tightening—watch NQ=F spillovers.",
                "Forced Yen carry-trade deleveraging is underway; prioritize downside hedges.",
                "Rapid USD/JPY selloff increases cross-asset volatility and gap-down risk."
            ],
            "zh": [
                "日圓急升（USD/JPY 重挫）觸發套利交易平倉警訊，留意風險資產承壓。",
                "USD/JPY 快速下探反映全球流動性收緊，需防範美股期貨連動回檔。",
                "日圓套利資金去槓桿跡象明顯，建議維持防禦配置與下檔對沖。",
                "匯市避險情緒升溫，日圓強彈易放大納指夜盤與開盤波動。"
            ]
        },
        "WATCH": {
            "en": [
                "Yen is firming moderately—monitor USD/JPY for any acceleration lower.",
                "Mild USD/JPY pullback warrants watching Asian-session liquidity flows.",
                "USD/JPY softening suggests early caution in global carry positioning.",
                "Keep an eye on Yen strength; a deeper break below -1.0% would signal stress."
            ],
            "zh": [
                "日圓溫和轉強，持續觀察 USD/JPY 是否進一步擴大跌幅。",
                "USD/JPY 小幅回落，留意亞洲時段流動性與期指連動變化。",
                "套利交易情緒略趨保守，暫未失控但需留意匯率關鍵支撐。",
                "日圓買盤浮現，若單日跌幅擴大至 -1.0% 以下將轉為警訊。"
            ]
        },
        "CALM": {
            "en": [
                "USD/JPY is stable—no signs of Yen carry-trade funding stress.",
                "Calm FX backdrop supports orderly global risk appetite.",
                "Steady USD/JPY keeps cross-market liquidity conditions benign.",
                "Carry-trade environment remains orderly with minimal FX spillover to tech."
            ],
            "zh": [
                "USD/JPY 走勢平穩，目前未見日圓套利平倉或流動性壓力。",
                "匯市環境安定，有利全球風險偏好維持正常運作。",
                "日圓匯率波動溫和，跨市場資金面未對科技股形成干擾。",
                "套利資金面穩定，亞洲時段未出現異常去槓桿訊號。"
            ]
        }
    },
    "frama": {
        "BULL": {
            "en": [
                "FRAMA (26) confirms a clean uptrend with low fractal noise.",
                "Price holds above a rising FRAMA midline—momentum favors trend-following.",
                "Low fractal dimension signals directional bullish efficiency."
            ],
            "zh": [
                "FRAMA (26) 確認多頭趨勢流暢，碎形雜訊偏低。",
                "現價穩居上揚的 FRAMA 中線之上，動能有利順勢持有。",
                "低碎形維度顯示上攻結構扎實，適合趨勢型策略運作。"
            ]
        },
        "CHOP": {
            "en": [
                "High fractal dimension flags choppy congestion—avoid chasing breakouts.",
                "FRAMA is flattening in sideways noise; TQQQ faces elevated volatility decay.",
                "Choppy market regime favors patience or defined-risk option spreads."
            ],
            "zh": [
                "碎形維度偏高顯示盤面震盪洗盤，不宜盲目追高殺低。",
                "FRAMA 趨於走平，TQQQ 在無方向震盪中易承受槓桿耗損。",
                "高雜訊盤整體制下宜降低換手頻率，或改採風險受控價差策略。"
            ]
        },
        "BEAR": {
            "en": [
                "Price remains below a declining FRAMA—bearish trend structure intact.",
                "FRAMA confirms directional downside pressure; respect risk limits.",
                "Clean bearish fractal alignment favors defensive positioning and hedges."
            ],
            "zh": [
                "現價位於下彎的 FRAMA 中線下方，空頭趨勢結構尚未扭轉。",
                "FRAMA 確認偏空方向性動能，操作應以風險控管為先。",
                "碎形指標顯示下跌趨勢明確，宜維持防禦姿態並保留對沖。"
            ]
        },
        "TRANSITION": {
            "en": [
                "FRAMA is in a transition phase—wait for clear directional confirmation.",
                "Price and FRAMA slope are diverging; regime inflection is developing.",
                "Mixed fractal structure calls for measured sizing until trend resolves."
            ],
            "zh": [
                "FRAMA 處於多空轉換過渡期，等待更明確的方向確認。",
                "價格與 FRAMA 斜率出現分歧，市場正醞釀體制轉折。",
                "趨勢訊號尚未完全統一，建議控制部位規模靜待表態。"
            ]
        }
    },
    "macd": {
        "ALIGNED_BULL": {
            "en": [
                "Daily and Monthly MACD are aligned bullish—secular and tactical trends agree.",
                "Dual-timeframe MACD resonance supports staying constructive on tech."
            ],
            "zh": [
                "日線與月線 MACD 同步多頭共振，長短線動能一致向上。",
                "雙週期動能齊步走強，為科技股多頭延續提供穩固支撐。"
            ]
        },
        "PULLBACK": {
            "en": [
                "Monthly MACD stays bullish while Daily cools—classic pullback inside an uptrend.",
                "Long-term momentum remains intact despite short-term daily digestion."
            ],
            "zh": [
                "月線維持多頭但日線轉弱，屬長多架構下的短線回調整理。",
                "大週期上升動能未破，留意日線止穩後的重新對齊訊號。"
            ]
        },
        "COUNTER_RALLY": {
            "en": [
                "Daily MACD is bouncing inside a bearish Monthly trend—treat as a counter-rally.",
                "Tactical bounce underway, but monthly momentum still urges leverage discipline."
            ],
            "zh": [
                "月線偏空但日線反彈，屬大趨勢弱勢下的逆勢反彈格局。",
                "短線雖有技術性反攻，但在月線翻多前仍應嚴控槓桿與對沖。"
            ]
        },
        "ALIGNED_BEAR": {
            "en": [
                "Both Daily and Monthly MACD are bearish—defensive posture is warranted.",
                "Dual-timeframe downside alignment argues against aggressive dip-buying."
            ],
            "zh": [
                "日線與月線 MACD 雙雙偏空，長短線動能同步向下。",
                "雙週期空頭排列下防禦優先，避免過早承接高槓桿部位。"
            ]
        }
    },
    "credit": {
        "STRESS_2SIGMA": {
            "en": [
                "Credit spreads breached +2σ—red-alert defense overrides equity bounces.",
                "Corporate credit stress is elevated; keep hedges active until spreads mean-revert."
            ],
            "zh": [
                "企業信用利差突破 +2σ 警戒線，強制紅燈防禦優先於股市反彈。",
                "信用市場壓力顯著升溫，利差收斂前宜維持對沖保護。"
            ]
        },
        "WIDENING_CAUTION": {
            "en": [
                "Credit spreads are widening above +1σ—early caution signal for risk assets.",
                "Monitor corporate credit closely; avoid expanding leverage while OAS drifts higher."
            ],
            "zh": [
                "信用利差擴大至 +1σ 以上，釋出風險資產早期警示。",
                "信用面出現輕微壓力，建議暫緩放大槓桿並密切追蹤利差變化。"
            ]
        },
        "NORMAL": {
            "en": [
                "Corporate credit spreads remain well-behaved with no systemic stress.",
                "Benign IG/HY credit conditions provide a stable floor for equities."
            ],
            "zh": [
                "企業信用利差維持正常區間，未見系統性流動性壓力。",
                "投資級與高收益債利差平穩，為股市提供健康的信用底層支撐。"
            ]
        }
    },
    "vol_spread": {
        "CHEAP_IV": {
            "en": [
                "Implied volatility sits below HV30—options are cheap for long-Vega hedges.",
                "Negative IV−HV30 spread favors asymmetric structures like Put Ratio Backspreads."
            ],
            "zh": [
                "隱含波動率低於 30 日歷史波動，選擇權定價偏低具長 Vega 優勢。",
                "IV − HV30 呈負溢價，有利布局具非對稱保護效果的對沖結構。"
            ]
        },
        "FAIR_IV": {
            "en": [
                "IV−HV30 spread is fairly priced—standard option structures are balanced.",
                "Options volatility is aligned with realized swings with no major pricing distortion."
            ],
            "zh": [
                "IV − HV30 波動溢價處於合理區間，選擇權定價與實際波動相符。",
                "隱含與歷史波動率大致平衡，無顯著定價偏離。"
            ]
        },
        "EXPENSIVE_IV": {
            "en": [
                "IV carries a steep premium over HV30—use defined-risk spreads to offset Vega crush.",
                "Rich option pricing favors vertical spreads over naked long puts."
            ],
            "zh": [
                "隱含波動率顯著高於歷史波動，宜採用價差策略抵銷 Vega 回落風險。",
                "選擇權權利金偏貴，使用風險受控價差比裸買賣權更具效率。"
            ]
        }
    }
}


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

    if wd == 5:
        return "closed"
    if wd == 6:
        return "overnight" if mins >= 18 * 60 else "closed"
    if wd == 4 and mins >= 20 * 60:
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


def calc_price_zscore(series: pd.Series, window: int = 20) -> tuple[float, float]:
    """Return (latest_zscore, 3-day_slope) of price relative to its 20-day mean."""
    if len(series) < window + 4:
        return 0.0, 0.0
    mean = series.rolling(window=window).mean()
    std = series.rolling(window=window).std().replace(0, np.nan)
    z = ((series - mean) / std).dropna()
    if len(z) < 4:
        return 0.0, 0.0
    latest = float(z.iloc[-1])
    prev3 = float(z.iloc[-4])
    return round(latest, 2), round(latest - prev3, 2)


def calc_macd(series: pd.Series, fast: int = 12, slow: int = 26, signal: int = 9) -> dict:
    """Calculate standard MACD (12, 26, 9) and return latest values."""
    if len(series) < slow + signal:
        return {"macd": 0.0, "signal": 0.0, "hist": 0.0, "bullish": False}
    ema_fast = series.ewm(span=fast, adjust=False).mean()
    ema_slow = series.ewm(span=slow, adjust=False).mean()
    macd_line = ema_fast - ema_slow
    sig_line = macd_line.ewm(span=signal, adjust=False).mean()
    hist = macd_line - sig_line
    m_val = round(float(macd_line.iloc[-1]), 2)
    s_val = round(float(sig_line.iloc[-1]), 2)
    h_val = round(float(hist.iloc[-1]), 2)
    return {
        "macd": m_val,
        "signal": s_val,
        "hist": h_val,
        "bullish": m_val > s_val,
    }


def get_monthly_macd(symbol: str) -> dict:
    """Fetch 10y monthly bars to compute accurate Monthly MACD (12, 26, 9)."""
    try:
        df_mo = yf.download(
            symbol, period="10y", interval="1mo", progress=False, auto_adjust=True
        )
        if isinstance(df_mo.columns, pd.MultiIndex):
            df_mo.columns = df_mo.columns.get_level_values(0)
        close_mo = df_mo["Close"].dropna()
        return calc_macd(close_mo)
    except Exception as e:
        print(f"[WARN] Monthly MACD fetch failed for {symbol}: {e}")
        return {"macd": 0.0, "signal": 0.0, "hist": 0.0, "bullish": False}


def calc_frama(df: pd.DataFrame, period: int = 26, band_mult: float = 1.5) -> dict:
    """
    John Ehlers' Fractal Adaptive Moving Average (FRAMA) with ATR bands.
    - period: 26 (must be an even integer; half = 13)
    - band_mult: 1.5 (Upper/Lower bands = FRAMA ± 1.5 * ATR(period))
    """
    clean = df[["High", "Low", "Close"]].dropna()
    high = clean["High"].values.astype(float)
    low = clean["Low"].values.astype(float)
    close = clean["Close"].values.astype(float)
    n = len(close)
    half = period // 2

    if n < period + 2:
        c = round(float(close[-1]), 2) if n > 0 else 0.0
        return {
            "value": c,
            "upper_band": c,
            "lower_band": c,
            "dist_pct": 0.0,
            "fractal_dim": 1.5,
            "band_pos": "INSIDE",
            "trend": "CHOP",
        }

    price = (high + low) / 2.0
    frama = np.copy(price)
    last_d = 1.5

    for i in range(period, n):
        n1 = (np.max(high[i - half + 1 : i + 1]) - np.min(low[i - half + 1 : i + 1])) / half
        n2 = (np.max(high[i - period + 1 : i - half + 1]) - np.min(low[i - period + 1 : i - half + 1])) / half
        n3 = (np.max(high[i - period + 1 : i + 1]) - np.min(low[i - period + 1 : i + 1])) / period

        if n1 > 0 and n2 > 0 and n3 > 0:
            d = (np.log(n1 + n2) - np.log(n3)) / np.log(2.0)
            last_d = d
        else:
            d = last_d

        alpha = float(np.clip(np.exp(-4.6 * (d - 1.0)), 0.01, 1.0))
        frama[i] = alpha * price[i] + (1.0 - alpha) * frama[i - 1]

    prev_close = np.roll(close, 1)
    prev_close[0] = close[0]
    tr = np.maximum(
        high - low,
        np.maximum(np.abs(high - prev_close), np.abs(low - prev_close)),
    )
    atr = float(pd.Series(tr).ewm(alpha=1 / period, min_periods=period, adjust=False).mean().iloc[-1])

    curr_frama = float(frama[-1])
    prev_frama = float(frama[-2])
    curr_close = float(close[-1])

    upper_band = curr_frama + band_mult * atr
    lower_band = curr_frama - band_mult * atr
    dist_pct = ((curr_close - curr_frama) / curr_frama) * 100.0

    if curr_close > upper_band:
        band_pos = "ABOVE_UPPER"
    elif curr_close < lower_band:
        band_pos = "BELOW_LOWER"
    else:
        band_pos = "INSIDE"

    if last_d >= 1.65:
        trend = "CHOP"
    elif curr_close > curr_frama and curr_frama >= prev_frama:
        trend = "BULL"
    elif curr_close < curr_frama and curr_frama <= prev_frama:
        trend = "BEAR"
    else:
        trend = "TRANSITION"

    return {
        "value": round(curr_frama, 2),
        "upper_band": round(upper_band, 2),
        "lower_band": round(lower_band, 2),
        "dist_pct": round(dist_pct, 2),
        "fractal_dim": round(float(last_d), 2),
        "band_pos": band_pos,
        "trend": trend,
    }


def _detect_pivots_for_tf(symbol: str, period: str, interval: str, left: int, right: int, curr_price: float) -> dict:
    """Detect HH/HL/LH/LL swing structure and forward breakout/breakdown triggers."""
    fallback = {
        "latest_pivot": "HL",
        "latest_pivot_price": curr_price,
        "high_state": "LH",
        "low_state": "HL",
        "breakout_hh": curr_price,
        "breakout_dist_pct": 0.0,
        "breakdown_ll": curr_price,
        "breakdown_dist_pct": 0.0,
        "bias": "TRANSITION_UP",
    }
    try:
        df = yf.download(
            symbol, period=period, interval=interval, prepost=False, progress=False, auto_adjust=True
        )
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
        df = df[["High", "Low", "Close"]].dropna()
        if len(df) < left + right + 10:
            return fallback

        highs = df["High"].values.astype(float)
        lows = df["Low"].values.astype(float)
        n = len(df)

        swing_highs = []
        swing_lows = []
        for i in range(left, n - right):
            h_win = highs[i - left : i + right + 1]
            l_win = lows[i - left : i + right + 1]
            if highs[i] == np.max(h_win):
                swing_highs.append((i, float(highs[i])))
            if lows[i] == np.min(l_win):
                swing_lows.append((i, float(lows[i])))

        if len(swing_highs) < 2 or len(swing_lows) < 2:
            return fallback

        h_prev_idx, h_prev = swing_highs[-2]
        h_last_idx, h_last = swing_highs[-1]
        l_prev_idx, l_prev = swing_lows[-2]
        l_last_idx, l_last = swing_lows[-1]

        high_state = "HH" if h_last > h_prev else "LH"
        low_state = "HL" if l_last > l_prev else "LL"

        if h_last_idx >= l_last_idx:
            latest_pivot = high_state
            latest_pivot_price = h_last
        else:
            latest_pivot = low_state
            latest_pivot_price = l_last

        if high_state == "HH" and low_state == "HL":
            bias = "BULLISH"
        elif high_state == "LH" and low_state == "LL":
            bias = "BEARISH"
        elif low_state == "HL" and high_state == "LH":
            bias = "TRANSITION_UP"
        else:
            bias = "TRANSITION_DOWN"

        bo_dist = ((h_last - curr_price) / curr_price) * 100.0 if curr_price > 0 else 0.0
        bd_dist = ((l_last - curr_price) / curr_price) * 100.0 if curr_price > 0 else 0.0

        return {
            "latest_pivot": latest_pivot,
            "latest_pivot_price": round(latest_pivot_price, 2),
            "high_state": high_state,
            "low_state": low_state,
            "breakout_hh": round(h_last, 2),
            "breakout_dist_pct": round(bo_dist, 2),
            "breakdown_ll": round(l_last, 2),
            "breakdown_dist_pct": round(bd_dist, 2),
            "bias": bias,
        }
    except Exception as e:
        print(f"[WARN] Structure pivot detection failed for {symbol} ({interval}): {e}")
        return fallback


def get_market_structure(symbol: str, curr_price: float) -> dict:
    """Compute 15m and 1h HH/HL/LH/LL structure triggers."""
    return {
        "tf15m": _detect_pivots_for_tf(symbol, period="5d", interval="15m", left=4, right=4, curr_price=curr_price),
        "tf1h": _detect_pivots_for_tf(symbol, period="30d", interval="1h", left=3, right=3, curr_price=curr_price),
    }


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


def get_etf_metrics(symbol: str, session_type: str, include_structure: bool = False) -> dict:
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

    ref_close = prev_close if session_type == "regular" else last_close
    day_chg_pct = ((display_price - ref_close) / ref_close) * 100.0
    m1_chg_pct = ((display_price - month_ago) / month_ago) * 100.0

    macd_daily = calc_macd(close)
    macd_monthly = get_monthly_macd(symbol)

    if macd_daily["bullish"] and macd_monthly["bullish"]:
        macd_regime = "ALIGNED_BULL"
    elif (not macd_daily["bullish"]) and macd_monthly["bullish"]:
        macd_regime = "PULLBACK"
    elif macd_daily["bullish"] and (not macd_monthly["bullish"]):
        macd_regime = "COUNTER_RALLY"
    else:
        macd_regime = "ALIGNED_BEAR"

    frama_data = calc_frama(df, period=26, band_mult=1.5)
    z20, z20_slope = calc_price_zscore(close, window=20)

    out = {
        "price": round(display_price, 2),
        "close": round(last_close, 2),
        "change_pct": round(day_chg_pct, 2),
        "return_1m": round(m1_chg_pct, 2),
        "ema50": round(calc_ema(close, 50), 2),
        "ema100": round(calc_ema(close, 100), 2),
        "ema200": round(calc_ema(close, 200), 2),
        "rsi14": calc_wilder_rsi(close, 14),
        "hv30": calc_hv30(close),
        "zscore_20d": z20,
        "zscore_20d_slope": z20_slope,
        "macd_daily": macd_daily,
        "macd_monthly": macd_monthly,
        "macd_regime": macd_regime,
        "frama": frama_data,
    }
    if include_structure:
        out["market_structure"] = get_market_structure(symbol, round(display_price, 2))
    return out


def get_nq_futures_aligned() -> dict:
    """
    Fetch E-mini Nasdaq-100 futures (NQ=F) 5m data and anchor % change
    to QQQ's actual last regular-session bar.
    """
    try:
        qqq_reg = yf.download("QQQ", period="5d", interval="5m", prepost=False, progress=False)
        if isinstance(qqq_reg.columns, pd.MultiIndex):
            qqq_reg.columns = qqq_reg.columns.get_level_values(0)
        qqq_reg = qqq_reg.dropna(subset=["Close"])
        if qqq_reg.index.tz is None:
            qqq_reg.index = qqq_reg.index.tz_localize("UTC").tz_convert("America/New_York")
        else:
            qqq_reg.index = qqq_reg.index.tz_convert("America/New_York")
        last_qqq_bar_ts = qqq_reg.index[-1]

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


def get_us10y_data() -> dict:
    """Fetch US 10-Year Treasury Yield (^TNX) and 10Y Note Futures (ZN=F)."""
    yield_pct = None
    change_bps = 0.0
    zn_price = None
    zn_change_pct = 0.0

    try:
        tnx = yf.download("^TNX", period="10d", interval="1d", progress=False, auto_adjust=False)
        if isinstance(tnx.columns, pd.MultiIndex):
            tnx.columns = tnx.columns.get_level_values(0)
        tnx_close = tnx["Close"].dropna()
        if len(tnx_close) >= 2:
            curr_y = float(tnx_close.iloc[-1])
            prev_y = float(tnx_close.iloc[-2])
            yield_pct = round(curr_y, 2)
            change_bps = round((curr_y - prev_y) * 100.0, 1)
    except Exception as e:
        print(f"[WARN] Failed to fetch ^TNX: {e}")

    try:
        zn = yf.download("ZN=F", period="10d", interval="1d", progress=False, auto_adjust=False)
        if isinstance(zn.columns, pd.MultiIndex):
            zn.columns = zn.columns.get_level_values(0)
        zn_close = zn["Close"].dropna()
        if len(zn_close) >= 2:
            curr_zn = float(zn_close.iloc[-1])
            prev_zn = float(zn_close.iloc[-2])
            zn_price = round(curr_zn, 2)
            zn_change_pct = round(((curr_zn - prev_zn) / prev_zn) * 100.0, 2)
    except Exception as e:
        print(f"[WARN] Failed to fetch ZN=F: {e}")

    if change_bps >= 6.0 or zn_change_pct <= -0.40:
        regime = "HEADWIND"
    elif change_bps <= -6.0 or zn_change_pct >= 0.40:
        regime = "TAILWIND"
    else:
        regime = "CALM"

    return {
        "yield_pct": yield_pct,
        "change_bps": change_bps,
        "zn_price": zn_price,
        "zn_change_pct": zn_change_pct,
        "regime": regime,
    }


def get_usdjpy_data() -> dict:
    """Fetch USD/JPY (JPY=X) 24/5 rate and 1-day % change."""
    try:
        fx = yf.download("JPY=X", period="10d", interval="1d", progress=False, auto_adjust=False)
        if isinstance(fx.columns, pd.MultiIndex):
            fx.columns = fx.columns.get_level_values(0)
        close = fx["Close"].dropna()
        if len(close) >= 2:
            curr = float(close.iloc[-1])
            prev = float(close.iloc[-2])
            chg_pct = round(((curr - prev) / prev) * 100.0, 2)

            if chg_pct <= -1.0:
                regime = "UNWIND"
            elif chg_pct <= -0.5:
                regime = "WATCH"
            else:
                regime = "CALM"

            return {
                "rate": round(curr, 2),
                "change_pct": chg_pct,
                "regime": regime,
            }
    except Exception as e:
        print(f"[WARN] Failed to fetch JPY=X: {e}")

    return {"rate": None, "change_pct": 0.0, "regime": "CALM"}


def get_vol_index(symbol: str, calc_5y_pct: bool = False) -> tuple[dict, pd.Series]:
    """Fetch daily close, % change, optional 5-year percentile + 3-day slope, and 1Y series."""
    try:
        period = "5y" if calc_5y_pct else "1y"
        df = yf.download(symbol, period=period, interval="1d", progress=False, auto_adjust=False)
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
        close = df["Close"].dropna()
        val = float(close.iloc[-1])
        prev = float(close.iloc[-2])
        chg_pct = ((val - prev) / prev) * 100.0
        out = {"value": round(val, 2), "change_pct": round(chg_pct, 2)}
        if calc_5y_pct and len(close) >= 20:
            pct_rank = float((close <= val).mean() * 100.0)
            slope_3d = val - float(close.iloc[-4]) if len(close) >= 4 else 0.0
            out["pct_5y"] = round(pct_rank, 1)
            out["slope_3d"] = round(slope_3d, 2)
        return out, close.tail(252)
    except Exception as e:
        print(f"[WARN] Failed to fetch {symbol}: {e}")
        return {"value": None, "change_pct": 0.0, "pct_5y": 50.0, "slope_3d": 0.0}, pd.Series(dtype=float)


def build_vol_history(vxn_series: pd.Series, vix_series: pd.Series) -> dict:
    """Align last 252 trading days of VIX and VXN for the 1Y rolling dashboard chart."""
    try:
        if vxn_series.empty or vix_series.empty:
            return {"dates": [], "vix": [], "vxn": []}
        df_vol = pd.DataFrame({"vix": vix_series, "vxn": vxn_series}).dropna().tail(252)
        dates = [d.strftime("%Y-%m-%d") for d in pd.to_datetime(df_vol.index)]
        return {
            "dates": dates,
            "vix": [round(float(x), 2) for x in df_vol["vix"].values],
            "vxn": [round(float(x), 2) for x in df_vol["vxn"].values],
        }
    except Exception as e:
        print(f"[WARN] Failed to align vol history: {e}")
        return {"dates": [], "vix": [], "vxn": []}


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
    """Calculate Nasdaq-100 breadth: 20/50/100/200-day EMAs, A/D, 52W H-L, 20D Highs, and McClellan Oscillator."""
    df = yf.download(
        tickers,
        period="2y",
        interval="1d",
        group_by="ticker",
        progress=False,
        auto_adjust=True,
        threads=True,
    )

    above_20 = above_50 = above_100 = above_200 = valid = 0
    adv = dec = unch = 0
    high_52w = low_52w = high_20d = 0
    close_dict = {}
    level0 = df.columns.get_level_values(0) if isinstance(df.columns, pd.MultiIndex) else []

    for tk in tickers:
        try:
            series = df[tk]["Close"].dropna() if tk in level0 else pd.Series(dtype=float)
            if len(series) < 200:
                continue
            price = float(series.iloc[-1])
            prev = float(series.iloc[-2])
            ema20 = calc_ema(series, 20)
            ema50 = calc_ema(series, 50)
            ema100 = calc_ema(series, 100)
            ema200 = calc_ema(series, 200)
            valid += 1
            if price > ema20:
                above_20 += 1
            if price > ema50:
                above_50 += 1
            if price > ema100:
                above_100 += 1
            if price > ema200:
                above_200 += 1

            # Daily A/D
            if price > prev:
                adv += 1
            elif price < prev:
                dec += 1
            else:
                unch += 1

            # 52W High / Low (252 trading days) & 20D High
            win_52 = series.tail(252)
            if price >= float(win_52.max()) * 0.999:
                high_52w += 1
            if price <= float(win_52.min()) * 1.001:
                low_52w += 1
            win_20 = series.tail(20)
            if price >= float(win_20.max()) * 0.999:
                high_20d += 1

            close_dict[tk] = series.tail(100)
        except Exception:
            continue

    # McClellan Oscillator = EMA(19) - EMA(39) of daily (Advancers - Decliners)
    mcclellan = 0.0
    if close_dict:
        try:
            close_df = pd.DataFrame(close_dict)
            diffs = close_df.diff()
            net_adv = (diffs > 0).sum(axis=1) - (diffs < 0).sum(axis=1)
            net_adv = net_adv.iloc[1:]  # skip first NaN row
            if len(net_adv) >= 39:
                ema19 = net_adv.ewm(span=19, adjust=False).mean()
                ema39 = net_adv.ewm(span=39, adjust=False).mean()
                mcclellan = round(float((ema19 - ema39).iloc[-1]), 1)
        except Exception as e:
            print(f"[WARN] McClellan Oscillator calculation failed: {e}")

    if valid == 0:
        return {
            "ema20": 0.0, "ema50": 0.0, "ema100": 0.0, "ema200": 0.0,
            "sample_size": 0, "above20_cnt": 0, "above50_cnt": 0, "above100_cnt": 0, "above200_cnt": 0,
            "adv": 0, "dec": 0, "unch": 0, "ad_ratio": 1.0,
            "high_52w": 0, "low_52w": 0, "net_hl_52w": 0, "high_20d_pct": 0.0, "mcclellan": 0.0,
        }

    ad_ratio = round(adv / dec, 2) if dec > 0 else float(adv)
    return {
        "ema20": round((above_20 / valid) * 100.0, 1),
        "ema50": round((above_50 / valid) * 100.0, 1),
        "ema100": round((above_100 / valid) * 100.0, 1),
        "ema200": round((above_200 / valid) * 100.0, 1),
        "above20_cnt": above_20,
        "above50_cnt": above_50,
        "above100_cnt": above_100,
        "above200_cnt": above_200,
        "sample_size": valid,
        "adv": adv,
        "dec": dec,
        "unch": unch,
        "ad_ratio": ad_ratio,
        "high_52w": high_52w,
        "low_52w": low_52w,
        "net_hl_52w": high_52w - low_52w,
        "high_20d_pct": round((high_20d / valid) * 100.0, 1),
        "mcclellan": mcclellan,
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


def calc_rolling_zscore(series: pd.Series, window: int = 252) -> tuple[float, float, float]:
    """Return (latest_value, rolling_zscore, 3-day_z_slope) over a 252-day window."""
    if len(series) < window:
        window = max(20, len(series))
    rolling_mean = series.rolling(window=window).mean()
    rolling_std = series.rolling(window=window).std().replace(0, np.nan)
    z_series = ((series - rolling_mean) / rolling_std).dropna()
    latest = float(series.iloc[-1])
    z_latest = float(z_series.iloc[-1]) if len(z_series) >= 1 else 0.0
    z_prev3 = float(z_series.iloc[-4]) if len(z_series) >= 4 else z_latest
    return round(latest, 4), round(z_latest, 2), round(z_latest - z_prev3, 2)


def get_credit_stress_zscore() -> dict:
    """Combine FRED IG/HY OAS with real-time yfinance IEF/LQD ratio into composite Z-Score + inflection."""
    result = {
        "ig_oas": None,
        "ig_oas_z": 0.0,
        "hy_oas": None,
        "hy_oas_z": 0.0,
        "ig_proxy_ratio": None,
        "ig_proxy_z": 0.0,
        "ig_proxy_z_slope_3d": 0.0,
        "composite_z": 0.0,
        "regime": "NORMAL",
        "alert_2sigma": False,
    }

    try:
        ig_s = fetch_fred_series("BAMLC0A0CM")
        hy_s = fetch_fred_series("BAMLH0A0HYM2")
        result["ig_oas"], result["ig_oas_z"], _ = calc_rolling_zscore(ig_s, 252)
        result["hy_oas"], result["hy_oas_z"], _ = calc_rolling_zscore(hy_s, 252)
    except Exception as e:
        print(f"[WARN] FRED credit OAS fetch failed: {e}")

    try:
        df = yf.download(
            ["IEF", "LQD"], period="2y", interval="1d", progress=False, auto_adjust=True
        )["Close"].dropna()
        ratio = df["IEF"] / df["LQD"]
        result["ig_proxy_ratio"], result["ig_proxy_z"], result["ig_proxy_z_slope_3d"] = calc_rolling_zscore(ratio, 252)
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


def build_mean_reversion_engine(
    qqq: dict, vxn: dict, fg: dict, breadth: dict, credit: dict
) -> dict:
    """
    5-Factor Mean-Reversion Tension Engine with Inflection Gating.
    Separates 'Extreme & Still Worsening (Falling Knife)' from
    'Extreme & Inflecting (Snap-Back Risk)' using real-time 3-day slopes.
    """
    comp_z = float(credit.get("composite_z", 0.0))
    credit_slope = float(credit.get("ig_proxy_z_slope_3d", 0.0))
    vxn_val = float(vxn.get("value") or 0.0)
    vxn_pct = float(vxn.get("pct_5y", 50.0))
    vxn_slope = float(vxn.get("slope_3d", 0.0))
    fg_score = float(fg.get("score", 50.0))
    qqq_z = float(qqq.get("zscore_20d", 0.0))
    qqq_z_slope = float(qqq.get("zscore_20d_slope", 0.0))
    b50 = float(breadth.get("ema50", 50.0))

    os_credit = comp_z >= 2.5
    os_vxn = (vxn_pct >= 90.0) or (vxn_val >= 30.0)
    os_fg = fg_score <= 20.0
    os_qqq = qqq_z <= -2.0
    os_breadth = b50 <= 25.0

    oversold_count = sum([os_credit, os_vxn, os_fg, os_qqq, os_breadth])
    os_inflecting = (
        (os_credit and credit_slope < 0)
        or (os_vxn and vxn_slope < 0)
        or (os_qqq and qqq_z_slope > 0)
        or (credit_slope < -0.15 and vxn_slope < -0.5)
    )

    ob_credit = comp_z <= -1.5
    ob_vxn = vxn_pct <= 15.0
    ob_fg = fg_score >= 80.0
    ob_qqq = qqq_z >= 2.0
    ob_breadth = b50 >= 85.0

    overbought_count = sum([ob_credit, ob_vxn, ob_fg, ob_qqq, ob_breadth])
    ob_inflecting = (
        (ob_vxn and vxn_slope > 0)
        or (ob_qqq and qqq_z_slope < 0)
        or (credit_slope > 0.15 and vxn_slope > 0.5)
    )

    if oversold_count >= 2:
        regime = "SNAPBACK_INFLECTING" if os_inflecting else "EXTREME_FALLING_KNIFE"
    elif overbought_count >= 2:
        regime = "EXHAUSTION_INFLECTING" if ob_inflecting else "EXTREME_EUPHORIA"
    else:
        regime = "NORMAL"

    return {
        "regime": regime,
        "oversold_count": oversold_count,
        "overbought_count": overbought_count,
        "os_inflecting": os_inflecting,
        "ob_inflecting": ob_inflecting,
        "factors": {
            "credit_z": {
                "val": comp_z,
                "slope": credit_slope,
                "extreme": "OS" if os_credit else ("OB" if ob_credit else "NONE"),
                "inflecting": (os_credit and credit_slope < 0) or (ob_credit and credit_slope > 0),
            },
            "vxn_pct": {
                "val": vxn_pct,
                "slope": vxn_slope,
                "extreme": "OS" if os_vxn else ("OB" if ob_vxn else "NONE"),
                "inflecting": (os_vxn and vxn_slope < 0) or (ob_vxn and vxn_slope > 0),
            },
            "fg": {
                "val": fg_score,
                "extreme": "OS" if os_fg else ("OB" if ob_fg else "NONE"),
            },
            "qqq_z20": {
                "val": qqq_z,
                "slope": qqq_z_slope,
                "extreme": "OS" if os_qqq else ("OB" if ob_qqq else "NONE"),
                "inflecting": (os_qqq and qqq_z_slope > 0) or (ob_qqq and qqq_z_slope < 0),
            },
            "breadth_50": {
                "val": b50,
                "extreme": "OS" if os_breadth else ("OB" if ob_breadth else "NONE"),
            },
        },
    }



def build_overall_meter(
    qqq: dict, breadth: dict, credit: dict, us10y: dict, usdjpy: dict, vxn: dict, mean_reversion: dict
) -> dict:
    """
    Compute the 0-100 Composite Market Posture Meter across 4 weighted pillars:
    - Trend & Momentum (30%): QQQ EMA alignment (0-3), MACD regime, FRAMA trend
    - Market Breadth (25%): NDX % above 50-day EMA & 3-MA average
    - Credit & Macro (25%): Credit Z-Score (with cap if >= +2.0 sigma), US10Y, USD/JPY
    - Volatility (20%): VXN level & 5Y percentile
    Plus a 3-state Predicted Direction pill driven by Mean-Reversion extremes/inflection
    first, falling back to 15m structure + FRAMA/MACD in normal ranges.
    """
    # 1. Trend & Momentum (0-100)
    ema_cnt = sum(
        1 for k in ("ema50", "ema100", "ema200")
        if qqq.get("price", 0) > qqq.get(k, float("inf"))
    )
    trend_score = (ema_cnt / 3.0) * 60.0
    macd_reg = qqq.get("macd_regime", "ALIGNED_BEAR")
    if macd_reg == "ALIGNED_BULL":
        trend_score += 20.0
    elif macd_reg == "PULLBACK":
        trend_score += 12.0
    elif macd_reg == "COUNTER_RALLY":
        trend_score += 8.0
    frama_trend = qqq.get("frama", {}).get("trend", "CHOP")
    if frama_trend == "BULL":
        trend_score += 20.0
    elif frama_trend in ("CHOP", "TRANSITION"):
        trend_score += 10.0

    # 2. Market Breadth (0-100)
    b50 = float(breadth.get("ema50", 50.0))
    b100 = float(breadth.get("ema100", 50.0))
    b200 = float(breadth.get("ema200", 50.0))
    b_avg = (b50 + b100 + b200) / 3.0
    breadth_score = float(np.clip(0.6 * b50 + 0.4 * b_avg, 0.0, 100.0))

    # 3. Credit & Macro (0-100)
    comp_z = float(credit.get("composite_z", 0.0))
    if comp_z >= 2.0:
        credit_score = 15.0
    elif comp_z >= 1.0:
        credit_score = 45.0
    elif comp_z >= 0.0:
        credit_score = 72.0
    else:
        credit_score = 88.0

    u10_reg = us10y.get("regime", "CALM")
    if u10_reg == "HEADWIND":
        credit_score -= 15.0
    elif u10_reg == "TAILWIND":
        credit_score += 10.0

    fx_reg = usdjpy.get("regime", "CALM")
    if fx_reg == "UNWIND":
        credit_score -= 20.0
    elif fx_reg == "WATCH":
        credit_score -= 8.0
    credit_score = float(np.clip(credit_score, 0.0, 100.0))

    # 4. Volatility (0-100)
    vxn_val = float(vxn.get("value") or 20.0)
    vxn_pct = float(vxn.get("pct_5y", 50.0))
    vol_level_score = float(np.clip(100.0 - ((vxn_val - 12.0) / 23.0) * 100.0, 0.0, 100.0))
    vol_pct_score = float(np.clip(100.0 - vxn_pct, 0.0, 100.0))
    vol_score = 0.6 * vol_level_score + 0.4 * vol_pct_score

    overall = round(
        0.30 * trend_score + 0.25 * breadth_score + 0.25 * credit_score + 0.20 * vol_score
    )
    overall = int(np.clip(overall, 0, 100))

    if comp_z >= 2.0 and overall > 42:
        overall = 42  # Soft cap under +2 sigma credit stress

    if overall >= 65:
        regime = "CONSTRUCTIVE"
    elif overall >= 35:
        regime = "CAUTIOUS"
    else:
        regime = "DEFENSIVE"

    # Predicted Direction (Mean-Reversion extremes/inflection first, then 15m structure + trend)
    mr_reg = mean_reversion.get("regime", "NORMAL")
    ms15_bias = qqq.get("market_structure", {}).get("tf15m", {}).get("bias", "TRANSITION_UP")

    if mr_reg == "SNAPBACK_INFLECTING":
        direction = "UP"
        dir_source = "MR_INFLECTION"
    elif mr_reg == "EXTREME_FALLING_KNIFE":
        direction = "DOWN"
        dir_source = "MR_KNIFE"
    elif mr_reg == "EXHAUSTION_INFLECTING":
        direction = "DOWN"
        dir_source = "MR_EXHAUSTION"
    elif mr_reg == "EXTREME_EUPHORIA":
        direction = "NEUTRAL"
        dir_source = "MR_OVERHEATED"
    elif ms15_bias == "BULLISH" and frama_trend == "BULL":
        direction = "UP"
        dir_source = "STRUCTURE_TREND"
    elif ms15_bias == "BEARISH" or frama_trend == "BEAR":
        direction = "DOWN"
        dir_source = "STRUCTURE_TREND"
    else:
        direction = "NEUTRAL"
        dir_source = "STRUCTURE_CHOP"

    # Load previous history from existing data.json to track delta & sparkline
    history = []
    if os.path.exists("data.json"):
        try:
            with open("data.json", "r", encoding="utf-8") as f:
                old_data = json.load(f)
            old_hist = old_data.get("overall_meter", {}).get("history", [])
            if isinstance(old_hist, list):
                history = [int(x) for x in old_hist if isinstance(x, (int, float))]
            elif "score" in old_data.get("overall_meter", {}):
                history = [int(old_data["overall_meter"]["score"])]
        except Exception:
            history = []

    prev_score = history[-1] if history else overall
    delta = overall - prev_score
    history.append(overall)
    history = history[-24:]  # Keep last 24 readings (~6 hours at 15m cadence)

    return {
        "score": overall,
        "delta": delta,
        "prev_score": prev_score,
        "history": history,
        "regime": regime,
        "direction": direction,
        "dir_source": dir_source,
        "components": {
            "trend": round(trend_score, 1),
            "breadth": round(breadth_score, 1),
            "credit_macro": round(credit_score, 1),
            "volatility": round(vol_score, 1),
        },
    }


def pick_active_narratives(
    qqq: dict, credit: dict, strategy: dict, us10y: dict, usdjpy: dict
) -> dict:
    """Select one fresh bilingual phrase per active regime from WORDING_BANK."""
    def _pick(category: str, key: str) -> dict:
        bucket = WORDING_BANK.get(category, {}).get(key, {})
        en_list = bucket.get("en", [""])
        zh_list = bucket.get("zh", [""])
        return {
            "en": random.choice(en_list),
            "zh": random.choice(zh_list),
        }

    return {
        "us10y": _pick("us10y", us10y.get("regime", "CALM")),
        "usdjpy": _pick("usdjpy", usdjpy.get("regime", "CALM")),
        "frama": _pick("frama", qqq.get("frama", {}).get("trend", "CHOP")),
        "macd": _pick("macd", qqq.get("macd_regime", "PULLBACK")),
        "credit": _pick("credit", credit.get("regime", "NORMAL")),
        "vol_spread": _pick("vol_spread", strategy.get("vol_regime", "FAIR_IV")),
    }


def _tag_headline(title: str) -> str:
    t = title.lower()
    if any(k in t for k in ("fed", "fomc", "powell", "yield", "treasury", "rate", "cpi", "inflation", "聯準會", "聯儲局", "美債", "息口", "利率", "通膨", "通脹")):
        return "FED/RATES"
    if any(k in t for k in ("nvda", "nvidia", "tsmc", "amd", "chip", "semi", "asml", "avgo", "輝達", "英偉達", "台積電", "晶片", "半導體")):
        return "SEMI"
    if any(k in t for k in ("ai", "openai", "microsoft", "apple", "meta", "google", "amazon", "tesla", "qqq", "nasdaq", "納斯達克", "納指", "科技股", "人工智能")):
        return "AI/TECH"
    if any(k in t for k in ("tariff", "war", "crash", "selloff", "credit", "default", "vix", "關稅", "暴跌", "拋售", "危機", "避險")):
        return "RISK"
    return "MACRO"


def get_breaking_news() -> dict:
    """Fetch EN (CNBC/Yahoo) and ZH (Google News HK) tech/macro RSS headlines with no API key."""
    headers = {"User-Agent": "Mozilla/5.0"}

    en_feeds = [
        "https://search.cnbc.com/rs/search/combinedcms/view.xml?partnerId=wrss01&id=19854910",
        "https://search.cnbc.com/rs/search/combinedcms/view.xml?partnerId=wrss01&id=10000664",
        "https://feeds.finance.yahoo.com/rss/2.0/headline?s=QQQ,NVDA,^TNX&region=US&lang=en-US",
    ]
    en_keywords = (
        "nasdaq", "qqq", "tech", "ai", "openai", "nvidia", "nvda", "chip", "semi",
        "fed", "fomc", "powell", "yield", "treasury", "inflation", "cpi", "jobs",
        "tariff", "earnings", "rate", "stock", "market", "credit"
    )
    en_items, seen_en = [], set()

    for url in en_feeds:
        try:
            resp = requests.get(url, headers=headers, timeout=10)
            root = ET.fromstring(resp.content)
            for item in root.findall(".//item")[:10]:
                title = (item.findtext("title") or "").strip()
                link = (item.findtext("link") or "").strip()
                if title and title not in seen_en and any(k in title.lower() for k in en_keywords):
                    seen_en.add(title)
                    en_items.append({"tag": _tag_headline(title), "title": title, "url": link})
        except Exception as e:
            print(f"[WARN] EN RSS fetch failed ({url}): {e}")

    zh_query = quote("(美股 OR 納斯達克 OR 納指 OR 輝達 OR 英偉達 OR 聯儲局 OR 聯準會 OR 美債) when:1d", safe="")
    zh_url = f"https://news.google.com/rss/search?q={zh_query}&hl=zh-HK&gl=HK&ceid=HK:zh-Hant"
    zh_items, seen_zh = [], set()

    try:
        resp = requests.get(zh_url, headers=headers, timeout=10)
        root = ET.fromstring(resp.content)
        for item in root.findall(".//item")[:12]:
            raw_title = (item.findtext("title") or "").strip()
            link = (item.findtext("link") or "").strip()
            # 1) Remove trailing " - Publisher Name"
            title = raw_title.rsplit(" - ", 1)[0].strip() if " - " in raw_title else raw_title
            # 2) Strip publisher section tags like "美股US Stocks Quote - 外圍新聞內容Golbal News Content"
            if "US Stocks Quote" in title:
                title = title.split("US Stocks Quote")[0].rstrip("美股 -|").strip()
            # 3) Catch any stray publisher typo "Golbal" -> "Global" or strip trailing section junk
            if "Golbal News Content" in title:
                title = title.replace("Golbal News Content", "").rstrip(" -|").strip()
            title = title.replace("Golbal", "Global").replace("golbal", "global")
            if title and title not in seen_zh:
                seen_zh.add(title)
                zh_items.append({"tag": _tag_headline(title), "title": title, "url": link})
    except Exception as e:
        print(f"[WARN] ZH RSS fetch failed: {e}")

    return {"en": en_items[:6], "zh": zh_items[:6]}


def main():
    now_et = datetime.now(ZoneInfo("America/New_York"))
    now_hkt = datetime.now(ZoneInfo("Asia/Hong_Kong"))
    session_type = detect_market_session(now_et)

    print(f"[INFO] Running update ({session_type}) at {now_hkt.strftime('%Y-%m-%d %H:%M HKT')}")

    tickers = get_ndx_tickers()
    qqq_data = get_etf_metrics("QQQ", session_type=session_type, include_structure=True)
    tqqq_data = get_etf_metrics("TQQQ", session_type=session_type, include_structure=True)
    qqqe_data = get_etf_metrics("QQQE", session_type=session_type, include_structure=False)
    iwm_data = get_etf_metrics("IWM", session_type=session_type, include_structure=False)
    nq_futures = get_nq_futures_aligned()
    us10y_data = get_us10y_data()
    usdjpy_data = get_usdjpy_data()
    vxn_data, vxn_series = get_vol_index("^VXN", calc_5y_pct=True)
    vix_data, vix_series = get_vol_index("^VIX", calc_5y_pct=False)
    vol_history = build_vol_history(vxn_series, vix_series)
    breadth_data = get_ndx_breadth(tickers)
    fg_data = get_fear_and_greed()
    credit_data = get_credit_stress_zscore()
    strategy_data = build_strategy_signals(qqq_data, vxn_data, breadth_data, credit_data)
    mean_reversion_data = build_mean_reversion_engine(
        qqq_data, vxn_data, fg_data, breadth_data, credit_data
    )
    overall_meter_data = build_overall_meter(
        qqq_data, breadth_data, credit_data, us10y_data, usdjpy_data, vxn_data, mean_reversion_data
    )
    active_narratives = pick_active_narratives(
        qqq_data, credit_data, strategy_data, us10y_data, usdjpy_data
    )
    breaking_news = get_breaking_news()

    payload = {
        "session_type": session_type,
        "updated_et": now_et.strftime("%b %d, %Y · %I:%M %p ET"),
        "updated_hkt": now_hkt.strftime("%b %d, %Y · %H:%M HKT"),
        "qqq": qqq_data,
        "tqqq": tqqq_data,
        "qqqe": qqqe_data,
        "iwm": iwm_data,
        "nq_futures": nq_futures,
        "us10y": us10y_data,
        "usdjpy": usdjpy_data,
        "vxn": vxn_data,
        "vix": vix_data,
        "vol_history": vol_history,
        "breadth": breadth_data,
        "fear_greed": fg_data,
        "credit_stress": credit_data,
        "strategy_signals": strategy_data,
        "mean_reversion": mean_reversion_data,
        "overall_meter": overall_meter_data,
        "active_narratives": active_narratives,
        "wording_bank": WORDING_BANK,
        "breaking_news": breaking_news,
    }

    with open("data.json", "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)

    print("[OK] data.json updated successfully.")


if __name__ == "__main__":
    main()
