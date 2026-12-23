"""
indicators.py — Centralized Technical Indicator Engine for NSE Stock Scanner v5.0
                 Institutional-Grade Intelligence for Retail Execution

All indicator calculations in one place, used by every scanner.
Supports: EMA, RSI, MACD, ADX, ATR, Bollinger Bands, VWAP, Supertrend,
          Ichimoku Cloud, Pivot Points, Fibonacci Retracement, Support/Resistance,
          CMF, MFI, Force Index, Relative Strength, Volatility Contraction Ratio,
          Delivery Volume Proxy.
"""

import pandas as pd
import numpy as np


# ═══════════════════════════════════════════════════════════════
#  MOVING AVERAGES
# ═══════════════════════════════════════════════════════════════

def ema(series: pd.Series, span: int) -> pd.Series:
    """Exponential Moving Average."""
    return series.ewm(span=span, adjust=False).mean()


def sma(series: pd.Series, window: int) -> pd.Series:
    """Simple Moving Average."""
    return series.rolling(window=window).mean()


def add_emas(df: pd.DataFrame, spans: list[int] = None) -> pd.DataFrame:
    """Add multiple EMAs to DataFrame."""
    if spans is None:
        spans = [9, 21, 50, 100, 200]
    for s in spans:
        df[f"EMA{s}"] = ema(df["Close"], s)
    return df


# ═══════════════════════════════════════════════════════════════
#  RSI
# ═══════════════════════════════════════════════════════════════

def rsi(series: pd.Series, period: int = 14) -> pd.Series:
    """Relative Strength Index (Wilder's method)."""
    delta = series.diff()
    gain = delta.where(delta > 0, 0.0)
    loss = -delta.where(delta < 0, 0.0)

    avg_gain = gain.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()

    rs = avg_gain / avg_loss.replace(0, np.nan)
    return 100 - (100 / (1 + rs))


def add_rsi(df: pd.DataFrame, period: int = 14) -> pd.DataFrame:
    """Add RSI column."""
    df["RSI"] = rsi(df["Close"], period)
    return df


# ═══════════════════════════════════════════════════════════════
#  MACD
# ═══════════════════════════════════════════════════════════════

def add_macd(df: pd.DataFrame, fast: int = 12, slow: int = 26, signal: int = 9) -> pd.DataFrame:
    """Add MACD, Signal, and Histogram."""
    ema_fast = ema(df["Close"], fast)
    ema_slow = ema(df["Close"], slow)
    df["MACD"] = ema_fast - ema_slow
    df["MACD_Signal"] = ema(df["MACD"], signal)
    df["MACD_Hist"] = df["MACD"] - df["MACD_Signal"]
    return df


# ═══════════════════════════════════════════════════════════════
#  ADX / DI+ / DI-
# ═══════════════════════════════════════════════════════════════

def add_adx(df: pd.DataFrame, period: int = 14) -> pd.DataFrame:
    """Add ADX, +DI, -DI columns."""
    high = df["High"]
    low = df["Low"]
    close = df["Close"]

    plus_dm = high.diff()
    minus_dm = -low.diff()

    plus_dm = plus_dm.where((plus_dm > minus_dm) & (plus_dm > 0), 0.0)
    minus_dm = minus_dm.where((minus_dm > plus_dm) & (minus_dm > 0), 0.0)

    tr1 = high - low
    tr2 = (high - close.shift()).abs()
    tr3 = (low - close.shift()).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)

    atr = tr.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
    plus_di = 100 * (plus_dm.ewm(alpha=1 / period, min_periods=period, adjust=False).mean() / atr)
    minus_di = 100 * (minus_dm.ewm(alpha=1 / period, min_periods=period, adjust=False).mean() / atr)

    dx = 100 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0, np.nan)
    adx = dx.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()

    df["ADX"] = adx
    df["DI_Plus"] = plus_di
    df["DI_Minus"] = minus_di
    return df


# ═══════════════════════════════════════════════════════════════
#  ATR
# ═══════════════════════════════════════════════════════════════

def add_atr(df: pd.DataFrame, period: int = 14) -> pd.DataFrame:
    """Add Average True Range."""
    high = df["High"]
    low = df["Low"]
    close = df["Close"]

    tr1 = high - low
    tr2 = (high - close.shift()).abs()
    tr3 = (low - close.shift()).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)

    df["ATR"] = tr.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
    return df


# ═══════════════════════════════════════════════════════════════
#  BOLLINGER BANDS
# ═══════════════════════════════════════════════════════════════

def add_bollinger(df: pd.DataFrame, period: int = 20, std_dev: float = 2.0) -> pd.DataFrame:
    """Add Bollinger Bands: Upper, Middle (SMA), Lower, %B, Bandwidth."""
    mid = sma(df["Close"], period)
    sd = df["Close"].rolling(window=period).std()

    df["BB_Upper"] = mid + std_dev * sd
    df["BB_Middle"] = mid
    df["BB_Lower"] = mid - std_dev * sd
    df["BB_PctB"] = (df["Close"] - df["BB_Lower"]) / (df["BB_Upper"] - df["BB_Lower"])
    df["BB_Width"] = (df["BB_Upper"] - df["BB_Lower"]) / mid * 100
    return df


# ═══════════════════════════════════════════════════════════════
#  VWAP (Volume Weighted Average Price)
# ═══════════════════════════════════════════════════════════════

def add_vwap(df: pd.DataFrame) -> pd.DataFrame:
    """Add cumulative VWAP (daily reset approximation using rolling 20-period)."""
    typical_price = (df["High"] + df["Low"] + df["Close"]) / 3
    cum_tp_vol = (typical_price * df["Volume"]).rolling(window=20).sum()
    cum_vol = df["Volume"].rolling(window=20).sum()
    df["VWAP"] = cum_tp_vol / cum_vol.replace(0, np.nan)
    return df


# ═══════════════════════════════════════════════════════════════
#  SUPERTREND
# ═══════════════════════════════════════════════════════════════

def add_supertrend(df: pd.DataFrame, period: int = 10, multiplier: float = 3.0) -> pd.DataFrame:
    """Add Supertrend indicator with direction and value."""
    high = df["High"].values
    low = df["Low"].values
    close = df["Close"].values
    n = len(df)

    # ATR for supertrend (vectorized)
    tr = np.zeros(n)
    tr[1:] = np.maximum(
        high[1:] - low[1:],
        np.maximum(
            np.abs(high[1:] - close[:-1]),
            np.abs(low[1:] - close[:-1])
        )
    )
    atr = pd.Series(tr).ewm(alpha=1 / period, min_periods=period, adjust=False).mean().values

    hl2 = (high + low) / 2
    upper_band = hl2 + multiplier * atr
    lower_band = hl2 - multiplier * atr

    supertrend = np.zeros(n)
    direction = np.zeros(n)  # 1 = bullish, -1 = bearish

    supertrend[0] = upper_band[0]
    direction[0] = 1

    for i in range(1, n):
        if close[i - 1] <= supertrend[i - 1]:
            # Previous was bearish
            supertrend[i] = upper_band[i]
            if close[i] > supertrend[i]:
                direction[i] = 1
                supertrend[i] = lower_band[i]
            else:
                direction[i] = -1
                supertrend[i] = min(supertrend[i], supertrend[i - 1]) if supertrend[i - 1] > 0 else supertrend[i]
        else:
            # Previous was bullish
            supertrend[i] = lower_band[i]
            if close[i] < supertrend[i]:
                direction[i] = -1
                supertrend[i] = upper_band[i]
            else:
                direction[i] = 1
                supertrend[i] = max(supertrend[i], supertrend[i - 1]) if supertrend[i - 1] > 0 else supertrend[i]

    df["Supertrend"] = supertrend
    df["ST_Direction"] = direction  # 1 = BUY, -1 = SELL
    return df


# ═══════════════════════════════════════════════════════════════
#  ICHIMOKU CLOUD
# ═══════════════════════════════════════════════════════════════

def add_ichimoku(df: pd.DataFrame, tenkan: int = 9, kijun: int = 26, senkou_b: int = 52) -> pd.DataFrame:
    """Add Ichimoku Cloud components."""
    high = df["High"]
    low = df["Low"]

    # Tenkan-sen (Conversion Line)
    df["Ichimoku_Tenkan"] = (high.rolling(tenkan).max() + low.rolling(tenkan).min()) / 2

    # Kijun-sen (Base Line)
    df["Ichimoku_Kijun"] = (high.rolling(kijun).max() + low.rolling(kijun).min()) / 2

    # Senkou Span A (Leading Span A) — shifted forward 26 periods
    df["Ichimoku_SpanA"] = ((df["Ichimoku_Tenkan"] + df["Ichimoku_Kijun"]) / 2).shift(kijun)

    # Senkou Span B (Leading Span B) — shifted forward 26 periods
    df["Ichimoku_SpanB"] = ((high.rolling(senkou_b).max() + low.rolling(senkou_b).min()) / 2).shift(kijun)

    # Cloud top/bottom
    df["Ichimoku_Cloud_Top"] = df[["Ichimoku_SpanA", "Ichimoku_SpanB"]].max(axis=1)
    df["Ichimoku_Cloud_Bottom"] = df[["Ichimoku_SpanA", "Ichimoku_SpanB"]].min(axis=1)

    return df


# ═══════════════════════════════════════════════════════════════
#  PIVOT POINTS (Classic)
# ═══════════════════════════════════════════════════════════════

def calculate_pivots(high: float, low: float, close: float) -> dict:
    """Calculate classic pivot points from a single bar."""
    pivot = (high + low + close) / 3
    r1 = 2 * pivot - low
    s1 = 2 * pivot - high
    r2 = pivot + (high - low)
    s2 = pivot - (high - low)
    r3 = high + 2 * (pivot - low)
    s3 = low - 2 * (high - pivot)
    return {
        "Pivot": round(pivot, 2),
        "R1": round(r1, 2), "R2": round(r2, 2), "R3": round(r3, 2),
        "S1": round(s1, 2), "S2": round(s2, 2), "S3": round(s3, 2),
    }


def add_pivots(df: pd.DataFrame) -> pd.DataFrame:
    """Add pivot points based on previous day's HLC."""
    pivots = df.apply(
        lambda row: calculate_pivots(row["High"], row["Low"], row["Close"]),
        axis=1, result_type="expand"
    )
    # Shift by 1 — pivots are calculated from PREVIOUS candle for NEXT day
    for col in pivots.columns:
        df[col] = pivots[col].shift(1)
    return df


# ═══════════════════════════════════════════════════════════════
#  FIBONACCI RETRACEMENT
# ═══════════════════════════════════════════════════════════════

def fibonacci_levels(swing_high: float, swing_low: float) -> dict:
    """Calculate Fibonacci retracement and extension levels."""
    diff = swing_high - swing_low
    return {
        "Fib_0": round(swing_high, 2),               # 0% (swing high)
        "Fib_236": round(swing_high - 0.236 * diff, 2),  # 23.6%
        "Fib_382": round(swing_high - 0.382 * diff, 2),  # 38.2%
        "Fib_500": round(swing_high - 0.500 * diff, 2),  # 50.0%
        "Fib_618": round(swing_high - 0.618 * diff, 2),  # 61.8%
        "Fib_786": round(swing_high - 0.786 * diff, 2),  # 78.6%
        "Fib_100": round(swing_low, 2),               # 100% (swing low)
        # Extensions
        "Fib_Ext_1272": round(swing_low - 0.272 * diff, 2) if diff > 0 else round(swing_high + 0.272 * diff, 2),
        "Fib_Ext_1618": round(swing_low - 0.618 * diff, 2) if diff > 0 else round(swing_high + 0.618 * diff, 2),
    }


def find_swing_points(df: pd.DataFrame, lookback: int = 60) -> tuple[float, float]:
    """Find recent swing high and swing low in the last `lookback` candles."""
    recent = df.tail(lookback)
    swing_high = float(recent["High"].max())
    swing_low = float(recent["Low"].min())
    return swing_high, swing_low


# ═══════════════════════════════════════════════════════════════
#  VOLUME ANALYSIS
# ═══════════════════════════════════════════════════════════════

def add_volume_analysis(df: pd.DataFrame, avg_period: int = 20) -> pd.DataFrame:
    """Add volume moving average, ratio, and OBV."""
    df["Vol_Avg20"] = sma(df["Volume"], avg_period)
    df["Vol_Ratio"] = df["Volume"] / df["Vol_Avg20"].replace(0, np.nan)

    # On-Balance Volume (vectorized)
    close_diff = df["Close"].diff()
    vol = df["Volume"].values
    direction = np.where(close_diff > 0, 1, np.where(close_diff < 0, -1, 0))
    df["OBV"] = (direction * vol).cumsum()
    df["OBV_EMA20"] = ema(df["OBV"], 20)

    # OBV Trend direction: is OBV above its 20-period EMA?
    df["OBV_Trend"] = (df["OBV"] > df["OBV_EMA20"]).astype(int)  # 1 = bullish accumulation

    return df


# ═══════════════════════════════════════════════════════════════
#  CHAIKIN MONEY FLOW (CMF)
#  Institutional accumulation/distribution detection.
#  CMF > +0.05  = Smart money buying (accumulation)
#  CMF < -0.05  = Smart money selling (distribution)
# ═══════════════════════════════════════════════════════════════

def add_cmf(df: pd.DataFrame, period: int = 20) -> pd.DataFrame:
    """
    Chaikin Money Flow — measures buying/selling pressure by volume.
    Positive CMF = more volume on up-closes = institutional accumulation.
    """
    high = df["High"]
    low = df["Low"]
    close = df["Close"]
    volume = df["Volume"]

    # Money Flow Multiplier: where close sits within the bar's range
    # +1 = closed at high (all buying), -1 = closed at low (all selling)
    hl_range = high - low
    mf_multiplier = ((close - low) - (high - close)) / hl_range.replace(0, np.nan)
    mf_multiplier = mf_multiplier.fillna(0)

    # Money Flow Volume
    mf_volume = mf_multiplier * volume

    # CMF = sum(MF Volume, N) / sum(Volume, N)
    df["CMF"] = mf_volume.rolling(window=period).sum() / volume.rolling(window=period).sum().replace(0, np.nan)

    return df


# ═══════════════════════════════════════════════════════════════
#  MONEY FLOW INDEX (MFI)
#  Volume-weighted RSI. Reveals institutional money pressure.
#  Unlike RSI (just price), MFI weighs by volume — so a
#  high-volume green candle carries more weight than a
#  low-volume one.
#  MFI 40-75 = healthy bullish flow
#  MFI > 80  = overbought on money flow (institutions may sell)
#  MFI < 20  = oversold (potential accumulation zone)
# ═══════════════════════════════════════════════════════════════

def add_mfi(df: pd.DataFrame, period: int = 14) -> pd.DataFrame:
    """
    Money Flow Index — volume-weighted RSI.
    """
    typical_price = (df["High"] + df["Low"] + df["Close"]) / 3
    raw_money_flow = typical_price * df["Volume"]

    # Positive and negative money flow
    tp_diff = typical_price.diff()
    positive_flow = raw_money_flow.where(tp_diff > 0, 0.0)
    negative_flow = raw_money_flow.where(tp_diff < 0, 0.0)

    positive_sum = positive_flow.rolling(window=period).sum()
    negative_sum = negative_flow.rolling(window=period).sum()

    money_ratio = positive_sum / negative_sum.replace(0, np.nan)
    df["MFI"] = 100 - (100 / (1 + money_ratio))

    return df


# ═══════════════════════════════════════════════════════════════
#  FORCE INDEX (Elder)
#  Combines price change × volume = raw institutional pressure.
#  13-period EMA smoothed. Positive & rising = institutions buying.
# ═══════════════════════════════════════════════════════════════

def add_force_index(df: pd.DataFrame, period: int = 13) -> pd.DataFrame:
    """
    Elder's Force Index — price change * volume, EMA smoothed.
    Positive = buying pressure, Negative = selling pressure.
    """
    raw_force = df["Close"].diff() * df["Volume"]
    df["Force_Index"] = ema(raw_force, period)
    df["Force_Positive"] = (df["Force_Index"] > 0).astype(int)  # 1 = bullish pressure

    return df


# ═══════════════════════════════════════════════════════════════
#  RELATIVE STRENGTH vs BENCHMARK (Nifty 50)
#  Ratio of stock price to Nifty. If this ratio is rising,
#  the stock is outperforming the market = institutional rotation
#  target. Institutions buy relative outperformers.
#
#  RS_Ratio = Stock Close / Nifty Close
#  RS_Positive = RS_Ratio > EMA(RS_Ratio, 21)  (outperforming)
# ═══════════════════════════════════════════════════════════════

def add_relative_strength(df: pd.DataFrame, nifty_df: pd.DataFrame = None) -> pd.DataFrame:
    """
    Relative Strength vs Nifty 50.
    If nifty_df is None, RS columns are set to neutral (1.0 / True).
    """
    if nifty_df is None or nifty_df.empty:
        df["RS_Ratio"] = 1.0
        df["RS_Positive"] = 1
        return df

    # Align Nifty data with stock data by date index
    try:
        nifty_close = nifty_df["Close"].reindex(df.index, method="ffill")
        df["RS_Ratio"] = df["Close"] / nifty_close.replace(0, np.nan)
        rs_ema = ema(df["RS_Ratio"].dropna(), 21)
        df["RS_EMA21"] = rs_ema.reindex(df.index)
        df["RS_Positive"] = (df["RS_Ratio"] > df["RS_EMA21"]).astype(int)
    except Exception:
        df["RS_Ratio"] = 1.0
        df["RS_Positive"] = 1

    return df


# ═══════════════════════════════════════════════════════════════
#  VOLATILITY CONTRACTION RATIO (VCR)
#  BB Width now / BB Width 20-period average.
#  VCR < 0.8 = volatility squeeze (institutions accumulating
#  quietly before a breakout). This is the "spring being
#  compressed" pattern.
#  VCR > 1.2 = volatility expanding (breakout in progress).
# ═══════════════════════════════════════════════════════════════

def add_vcr(df: pd.DataFrame) -> pd.DataFrame:
    """
    Volatility Contraction Ratio using Bollinger Band Width.
    Requires BB_Width to already be calculated.
    """
    if "BB_Width" not in df.columns:
        df = add_bollinger(df)

    bb_w_avg = sma(df["BB_Width"], 20)
    df["VCR"] = df["BB_Width"] / bb_w_avg.replace(0, np.nan)
    df["BB_Squeeze"] = (df["VCR"] < 0.8).astype(int)  # 1 = squeeze active

    return df


# ═══════════════════════════════════════════════════════════════
#  DELIVERY VOLUME PROXY
#  Using close position within the bar as a proxy for delivery.
#  (Close - Low) / (High - Low) → how much of the bar was "held"
#  Values > 0.7 with high volume = likely institutional delivery
#  (they're parking money, not scalping).
# ═══════════════════════════════════════════════════════════════

def add_delivery_proxy(df: pd.DataFrame) -> pd.DataFrame:
    """
    Delivery Volume Proxy based on close position in the bar.
    High values (>0.7) with above-average volume = institutional delivery.
    """
    hl_range = df["High"] - df["Low"]
    df["Close_Position"] = (df["Close"] - df["Low"]) / hl_range.replace(0, np.nan)
    df["Close_Position"] = df["Close_Position"].fillna(0.5)

    # Delivery signal: close in upper 30% of bar AND volume > 1.5x avg
    vol_ratio = df.get("Vol_Ratio", df["Volume"] / df["Volume"].rolling(20).mean())
    df["Delivery_Signal"] = ((df["Close_Position"] > 0.7) & (vol_ratio > 1.5)).astype(int)

    return df


# ═══════════════════════════════════════════════════════════════
#  EMA SLOPE (Trend Direction Confirmation)
#  Rising EMA50 = Stage 2 uptrend (Weinstein)
#  Falling EMA50 = Stage 4 downtrend
# ═══════════════════════════════════════════════════════════════

def add_ema_slope(df: pd.DataFrame, ema_col: str = "EMA50", lookback: int = 10) -> pd.DataFrame:
    """
    Calculate the slope of an EMA over `lookback` periods.
    Positive slope = rising trend. Useful for Stage 2 detection.
    """
    if ema_col not in df.columns:
        return df

    slope = df[ema_col] - df[ema_col].shift(lookback)
    col_name = f"{ema_col}_Slope"
    df[col_name] = slope
    df[f"{ema_col}_Rising"] = (slope > 0).astype(int)  # 1 = EMA is rising

    return df


# ═══════════════════════════════════════════════════════════════
#  SUPPORT / RESISTANCE ZONES
# ═══════════════════════════════════════════════════════════════

def find_support_resistance(df: pd.DataFrame, lookback: int = 60, num_levels: int = 3) -> dict:
    """
    Find key support and resistance levels using pivot-based clustering.
    Returns dict with 'support' and 'resistance' lists.
    """
    recent = df.tail(lookback)
    close = float(recent["Close"].iloc[-1])

    # Collect potential levels: recent highs and lows
    highs = recent["High"].values
    lows = recent["Low"].values

    # Find local peaks and troughs
    resistance_levels = []
    support_levels = []

    for i in range(2, len(recent) - 2):
        # Local high (resistance)
        if highs[i] > highs[i - 1] and highs[i] > highs[i - 2] and highs[i] > highs[i + 1] and highs[i] > highs[i + 2]:
            if highs[i] > close:
                resistance_levels.append(float(highs[i]))
            else:
                support_levels.append(float(highs[i]))

        # Local low (support)
        if lows[i] < lows[i - 1] and lows[i] < lows[i - 2] and lows[i] < lows[i + 1] and lows[i] < lows[i + 2]:
            if lows[i] < close:
                support_levels.append(float(lows[i]))
            else:
                resistance_levels.append(float(lows[i]))

    # Sort and deduplicate (cluster nearby levels within 1%)
    def cluster_levels(levels, max_levels):
        if not levels:
            return []
        levels = sorted(set(levels))
        clustered = [levels[0]]
        for level in levels[1:]:
            if abs(level - clustered[-1]) / clustered[-1] > 0.01:
                clustered.append(level)
        return clustered[:max_levels]

    support = sorted(cluster_levels(support_levels, num_levels), reverse=True)
    resistance = sorted(cluster_levels(resistance_levels, num_levels))

    return {"support": support, "resistance": resistance}


# ═══════════════════════════════════════════════════════════════
#  RETURN CALCULATIONS
# ═══════════════════════════════════════════════════════════════

def add_returns(df: pd.DataFrame) -> pd.DataFrame:
    """Add multi-period return columns."""
    close = df["Close"]
    n = len(df)

    df["Return_1W"] = (close / close.shift(5) - 1) * 100 if n >= 6 else 0
    df["Return_1M"] = (close / close.shift(21) - 1) * 100 if n >= 22 else 0
    df["Return_3M"] = (close / close.shift(63) - 1) * 100 if n >= 64 else 0
    df["Return_6M"] = (close / close.shift(126) - 1) * 100 if n >= 127 else 0
    df["Return_1Y"] = (close / close.shift(252) - 1) * 100 if n >= 253 else 0

    # 52-week high
    lookback = min(252, n)
    df["High_52W"] = df["High"].rolling(window=lookback).max()
    df["Pct_From_52W_High"] = (close - df["High_52W"]) / df["High_52W"] * 100

    return df


# ═══════════════════════════════════════════════════════════════
#  MOMENTUM & EXHAUSTION
# ═══════════════════════════════════════════════════════════════

def add_macd_histogram_momentum(df: pd.DataFrame) -> pd.DataFrame:
    """Track MACD histogram direction changes and momentum divergence.
    
    Adds columns:
        MACD_Hist_Dir: 1 if histogram increasing, -1 if decreasing
        MACD_Hist_Shrinking: True if histogram shrinking for 2+ bars
        MACD_Hist_Bars_Shrinking: Count of consecutive shrinking bars
    """
    if "MACD_Hist" not in df.columns:
        df = add_macd(df)
        
    hist = df["MACD_Hist"]
    prev_hist = hist.shift(1)
    
    df["MACD_Hist_Dir"] = np.where(hist > prev_hist, 1, np.where(hist < prev_hist, -1, 0))
    
    # Shrinking: Absolute value of hist is smaller than prev, and sign is same
    is_shrinking = (hist.abs() < prev_hist.abs()) & (np.sign(hist) == np.sign(prev_hist))
    
    # Count consecutive shrinking bars
    shrink_count = np.zeros(len(df))
    is_shrink_arr = is_shrinking.values
    
    for i in range(1, len(df)):
        if is_shrink_arr[i]:
            shrink_count[i] = shrink_count[i-1] + 1
        else:
            shrink_count[i] = 0
            
    df["MACD_Hist_Bars_Shrinking"] = shrink_count
    df["MACD_Hist_Shrinking"] = df["MACD_Hist_Bars_Shrinking"] >= 2
    return df

def add_rsi_momentum(df: pd.DataFrame, lookback: int = 3) -> pd.DataFrame:
    """Track RSI rate of change to detect momentum shifts.
    
    Adds columns:
        RSI_ROC: RSI change over lookback period
        RSI_Dropping: True if RSI dropped > 8 points over lookback (for BUY invalidation)
        RSI_Rising: True if RSI rose > 8 points over lookback (for SELL invalidation)
    """
    if "RSI" not in df.columns:
        df = add_rsi(df)
        
    df["RSI_ROC"] = df["RSI"] - df["RSI"].shift(lookback)
    df["RSI_Dropping"] = df["RSI_ROC"] < -8
    df["RSI_Rising"] = df["RSI_ROC"] > 8
    return df

def add_volume_exhaustion(df: pd.DataFrame) -> pd.DataFrame:
    """Detect volume climax (exhaustion) patterns.
    
    A volume exhaustion occurs when volume spikes > 3x average AND
    the candle shows reversal characteristics (close in opposite half of range).
    
    Adds columns:
        Vol_Exhaustion_Bull: True if high-vol bearish exhaustion (potential bull reversal)
        Vol_Exhaustion_Bear: True if high-vol bullish exhaustion (potential bear reversal)
    """
    if "Vol_Ratio" not in df.columns:
        df = add_volume_analysis(df)
        
    vol_spike = df["Vol_Ratio"] > 3.0
    candle_range = df["High"] - df["Low"]
    
    # Handle division by zero
    close_from_low = np.where(candle_range > 0, (df["Close"] - df["Low"]) / candle_range, 0)
    close_from_high = np.where(candle_range > 0, (df["High"] - df["Close"]) / candle_range, 0)
    
    was_falling = df["Close"] < df["Open"]
    was_rising = df["Close"] > df["Open"]
    
    df["Vol_Exhaustion_Bull"] = vol_spike & (close_from_low > 0.7) & was_falling
    df["Vol_Exhaustion_Bear"] = vol_spike & (close_from_high > 0.7) & was_rising
    return df

def add_candle_patterns(df: pd.DataFrame) -> pd.DataFrame:
    """Detect key reversal candlestick patterns.
    
    Adds column:
        Candle_Pattern: String label or None
            'engulfing_bull' - Bullish engulfing
            'engulfing_bear' - Bearish engulfing
            'pin_bar_bull' - Bullish pin bar (hammer)
            'pin_bar_bear' - Bearish pin bar (shooting star)
            None - No pattern detected
    """
    op = df["Open"]
    cl = df["Close"]
    hi = df["High"]
    lo = df["Low"]
    
    prev_op = op.shift(1)
    prev_cl = cl.shift(1)
    
    # Engulfing
    prev_bearish = prev_cl < prev_op
    curr_bullish = cl > op
    engulf_bull = prev_bearish & curr_bullish & (cl > prev_op) & (op < prev_cl)
    
    prev_bullish = prev_cl > prev_op
    curr_bearish = cl < op
    engulf_bear = prev_bullish & curr_bearish & (cl < prev_op) & (op > prev_cl)
    
    # Pin bars
    body = (cl - op).abs()
    lower_shadow = np.minimum(op, cl) - lo
    upper_shadow = hi - np.maximum(op, cl)
    
    # Optional context (close < EMA9) for bullish pin bar
    if "EMA9" in df.columns:
        after_decline = cl < df["EMA9"]
        after_rise = cl > df["EMA9"]
    else:
        after_decline = True
        after_rise = True
        
    pin_bar_bull = (lower_shadow > 2 * body) & (upper_shadow < 0.3 * lower_shadow) & after_decline
    pin_bar_bear = (upper_shadow > 2 * body) & (lower_shadow < 0.3 * upper_shadow) & after_rise
    
    patterns = pd.Series([None] * len(df), index=df.index)
    patterns.loc[engulf_bull] = 'engulfing_bull'
    patterns.loc[engulf_bear] = 'engulfing_bear'
    patterns.loc[pin_bar_bull] = 'pin_bar_bull'
    patterns.loc[pin_bar_bear] = 'pin_bar_bear'
    
    df["Candle_Pattern"] = patterns
    return df

def add_fast_supertrend(df: pd.DataFrame, period: int = 7, multiplier: float = 2.0) -> pd.DataFrame:
    """Faster Supertrend for exit/reversal signals.
    
    More responsive than the default Supertrend (period=10, mult=3.0).
    Used to detect early trend changes before the slower Supertrend flips.
    
    Adds columns:
        Fast_ST: Fast Supertrend line value
        Fast_ST_Dir: 1 (bullish) or -1 (bearish)
    """
    high = df["High"].values
    low = df["Low"].values
    close = df["Close"].values
    n = len(df)

    # ATR for supertrend (vectorized)
    tr = np.zeros(n)
    if n > 1:
        tr[1:] = np.maximum(
            high[1:] - low[1:],
            np.maximum(
                np.abs(high[1:] - close[:-1]),
                np.abs(low[1:] - close[:-1])
            )
        )
    atr = pd.Series(tr).ewm(alpha=1 / period, min_periods=period, adjust=False).mean().values

    hl2 = (high + low) / 2
    upper_band = hl2 + multiplier * atr
    lower_band = hl2 - multiplier * atr

    supertrend = np.zeros(n)
    direction = np.zeros(n)  # 1 = bullish, -1 = bearish

    if n > 0:
        supertrend[0] = upper_band[0]
        direction[0] = 1

    for i in range(1, n):
        if close[i - 1] <= supertrend[i - 1]:
            # Previous was bearish
            supertrend[i] = upper_band[i]
            if close[i] > supertrend[i]:
                direction[i] = 1
                supertrend[i] = lower_band[i]
            else:
                direction[i] = -1
                supertrend[i] = min(supertrend[i], supertrend[i - 1]) if supertrend[i - 1] > 0 else supertrend[i]
        else:
            # Previous was bullish
            supertrend[i] = lower_band[i]
            if close[i] < supertrend[i]:
                direction[i] = -1
                supertrend[i] = upper_band[i]
            else:
                direction[i] = 1
                supertrend[i] = max(supertrend[i], supertrend[i - 1]) if supertrend[i - 1] > 0 else supertrend[i]

    df["Fast_ST"] = supertrend
    df["Fast_ST_Dir"] = direction  # 1 = BUY, -1 = SELL
    return df


# ═══════════════════════════════════════════════════════════════
#  COMPOSITE — Run all indicators at once
# ═══════════════════════════════════════════════════════════════

def add_all_indicators(df: pd.DataFrame, ema_spans: list[int] = None, nifty_df: pd.DataFrame = None) -> pd.DataFrame:
    """Run all indicator calculations on a DataFrame. Returns enriched DataFrame."""
    if len(df) < 50:
        return df

    df = add_emas(df, ema_spans)
    df = add_rsi(df)
    df = add_macd(df)
    df = add_adx(df)
    df = add_atr(df)
    df = add_bollinger(df)
    df = add_vwap(df)
    df = add_supertrend(df)
    df = add_ichimoku(df)
    df = add_volume_analysis(df)
    df = add_returns(df)
    df = add_pivots(df)

    # New institutional indicators
    df = add_cmf(df)
    df = add_mfi(df)
    df = add_force_index(df)
    df = add_relative_strength(df, nifty_df)
    df = add_vcr(df)
    df = add_delivery_proxy(df)

    # New momentum and exhaustion indicators
    df = add_macd_histogram_momentum(df)
    df = add_rsi_momentum(df)
    df = add_volume_exhaustion(df)
    df = add_candle_patterns(df)
    df = add_fast_supertrend(df)

    # Trend maturity (for pullback entry filtering)
    df = add_trend_maturity(df)

    return df


# ═══════════════════════════════════════════════════════════════
#  TREND MATURITY COUNTER
#  Counts consecutive candles where close is above/below EMA9.
#  High values (>8) indicate the impulse wave is exhausted and
#  entering now risks catching the peak/trough.
#  Used by PullbackEntryManager to reject late entries.
# ═══════════════════════════════════════════════════════════════

def add_trend_maturity(df: pd.DataFrame, ema_col: str = "EMA9") -> pd.DataFrame:
    """Count consecutive candles where close is above/below EMA.

    Adds columns:
        Trend_Maturity_Bull: Consecutive candles with close > EMA9
        Trend_Maturity_Bear: Consecutive candles with close < EMA9

    A high maturity (>8) means the trend has been running for a while
    and a pullback is likely before the next leg.
    """
    if ema_col not in df.columns:
        df["Trend_Maturity_Bull"] = 0
        df["Trend_Maturity_Bear"] = 0
        return df

    close = df["Close"].values
    ema = df[ema_col].values
    n = len(df)

    bull_count = np.zeros(n)
    bear_count = np.zeros(n)

    for i in range(n):
        if np.isnan(ema[i]):
            continue
        if close[i] > ema[i]:
            bull_count[i] = (bull_count[i - 1] + 1) if i > 0 else 1
            bear_count[i] = 0
        elif close[i] < ema[i]:
            bear_count[i] = (bear_count[i - 1] + 1) if i > 0 else 1
            bull_count[i] = 0
        else:
            # Close == EMA — carry forward previous counts
            if i > 0:
                bull_count[i] = bull_count[i - 1]
                bear_count[i] = bear_count[i - 1]

    df["Trend_Maturity_Bull"] = bull_count.astype(int)
    df["Trend_Maturity_Bear"] = bear_count.astype(int)

    return df

