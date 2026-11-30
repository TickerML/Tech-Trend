def get_nq_futures_aligned() -> dict:
    """
    Fetch E-mini Nasdaq-100 futures (NQ=F) 5m data and anchor % change
    to QQQ's actual last regular-session bar (handles both 16:00 ET closes
    and 13:00 ET holiday early closes automatically).
    """
    try:
        # 1. 取得 QQQ 最近一根正規盤 5 分鐘 K 線的時間（自動相容 13:00 ET 提早收市）
        qqq_reg = yf.download("QQQ", period="5d", interval="5m", prepost=False, progress=False)
        if isinstance(qqq_reg.columns, pd.MultiIndex):
            qqq_reg.columns = qqq_reg.columns.get_level_values(0)
        qqq_reg = qqq_reg.dropna(subset=["Close"])
        if qqq_reg.index.tz is None:
            qqq_reg.index = qqq_reg.index.tz_localize("UTC").tz_convert("America/New_York")
        else:
            qqq_reg.index = qqq_reg.index.tz_convert("America/New_York")
        last_qqq_bar_ts = qqq_reg.index[-1]

        # 2. 抓取 NQ=F 5 分鐘線並對齊到同一時間點（或之前最近一根）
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
