"""
signal_config.py — Data-Driven Signal Scoring Configurations

All scoring weights and thresholds for the Smart Confluence system
are defined here as plain dicts. Edit the FNO_CONFIG or SWING_CONFIG
dicts to tune strategies without touching evaluation code.

Strategies:
  - F&O Intraday (10-Factor: EMA50, VWAP, Volume, ADX, BB, CMF, MFI, DI, RSI quality + OI bonus)
  - Swing 2-3 Day (9-Factor: EMA50, Volume, ADX, CMF, MFI, BB, Supertrend dist, DI, RSI quality)

Usage:
    from signal_config import evaluate_signal, FNO_CONFIG, SWING_CONFIG
    result = evaluate_signal(last_row, FNO_CONFIG)
    if result:
        signal, score = result  # ("BUY", 82) or ("SELL", 75)
"""

import pandas as pd
import numpy as np


# ═══════════════════════════════════════════════════════════════
#  SCORING HELPER FUNCTIONS
#
#  These small functions implement the two scoring patterns used
#  throughout the confluence system:
#    1. Threshold scoring:  value > T  (or >=)
#    2. Range scoring:      lo < value < hi  (open or closed)
#  Tiers are always evaluated top-down; the first match wins.
# ═══════════════════════════════════════════════════════════════

def _score_gt(value, tiers):
    """Strict greater-than: returns points for the first tier where value > threshold.

    Args:
        value: The indicator value to score.
        tiers: List of (threshold, points), sorted descending by threshold.
    """
    for threshold, points in tiers:
        if value > threshold:
            return points
    return 0


def _score_gte(value, tiers):
    """Greater-than-or-equal: returns points for the first tier where value >= threshold.

    Args:
        value: The indicator value to score.
        tiers: List of (threshold, points), sorted descending by threshold.
    """
    for threshold, points in tiers:
        if value >= threshold:
            return points
    return 0


def _score_open_range(value, tiers, default=0):
    """Open-interval range: returns points for the first tier where lo < value < hi.

    Args:
        value: The indicator value to score.
        tiers: List of (lo, hi, points), evaluated top-down.
        default: Points to return if no tier matches.
    """
    for lo, hi, points in tiers:
        if lo < value < hi:
            return points
    return default


def _score_closed_range(value, tiers, default=0):
    """Closed-interval range: returns points for the first tier where lo <= value <= hi.

    Args:
        value: The indicator value to score.
        tiers: List of (lo, hi, points), evaluated top-down.
        default: Points to return if no tier matches.
    """
    for lo, hi, points in tiers:
        if lo <= value <= hi:
            return points
    return default


def _score_range_then_gt(value, cfg):
    """Combined scoring: try open-range tiers first, then strict-gt tiers, then base.

    Used for EMA50 spread, VWAP distance, and Supertrend distance where
    the top tier may be a range (e.g., 2 < spread < 6) and remaining
    tiers are simple thresholds (e.g., spread > 1).

    Args:
        value: The computed indicator value (spread, distance, etc.).
        cfg: Dict with optional keys:
            range_tiers: [(lo, hi, points), ...]
            gt_tiers:    [(threshold, points), ...]
            base:        int (default 0)
    """
    for lo, hi, points in cfg.get("range_tiers", []):
        if lo < value < hi:
            return points
    for threshold, points in cfg.get("gt_tiers", []):
        if value > threshold:
            return points
    return cfg.get("base", 0)


# ═══════════════════════════════════════════════════════════════
#  F&O INTRADAY CONFIGURATION
#
#  10-Factor Smart Confluence:
#    Gates: EMA9/21 alignment + RSI zone + Supertrend direction
#    Scoring (0–100): EMA50 spread, VWAP distance, Volume ratio,
#      ADX, Bollinger %B, CMF, MFI, DI diff, RSI quality
#    Plus OI bonus (added externally by the scanner)
# ═══════════════════════════════════════════════════════════════

FNO_CONFIG = {
    "name": "F&O",
    "required_columns": [
        "RSI", "EMA9", "EMA21", "EMA50", "Vol_Ratio", "ADX",
        "Supertrend", "ST_Direction", "VWAP", "BB_PctB", "CMF", "MFI",
        "DI_Plus", "DI_Minus",
    ],

    # ── BUY side ──
    "buy": {
        "gates": {"rsi": (40, 75)},

        # EMA50 spread: (ema9 − ema50) / ema50 × 100
        "ema50": {
            "gt_tiers": [(2, 12), (1, 9), (0.3, 6)],
            "base": 3,
        },
        # VWAP distance: (close − vwap) / vwap × 100
        "vwap": {
            "range_tiers": [(0.3, 1.5, 12), (0, 2.5, 9)],
            "gt_tiers": [(0, 5)],
        },
        # Volume ratio (uses >= matching)
        "volume": {"tiers": [(2.0, 15), (1.5, 12), (1.2, 8), (1.0, 3)]},
        # ADX trend strength
        "adx": {"tiers": [(30, 12), (22, 9), (18, 5)]},
        # Bollinger %B (open ranges)
        "bb": {"tiers": [(0.55, 0.85, 8), (0.4, 0.95, 5), (0.2, 1.0, 2)]},
        # CMF money flow (sign-flipped for SELL by evaluator)
        "cmf": {"tiers": [(0.10, 14), (0.05, 10), (0, 6)]},
        # MFI (closed ranges)
        "mfi": {"tiers": [(50, 68, 12), (40, 78, 8), (35, 82, 4)]},
        # DI differential (di_plus − di_minus for BUY)
        "di": {"tiers": [(10, 10), (5, 7), (0, 4)]},
        # RSI quality bonus (closed ranges, default 1)
        "rsi_quality": {"tiers": [(55, 65, 5), (50, 70, 3)], "default": 1},
    },

    # ── SELL side ──
    "sell": {
        "gates": {"rsi": (25, 60)},

        "ema50": {
            "gt_tiers": [(2, 12), (1, 9), (0.3, 6)],
            "base": 3,
        },
        "vwap": {
            "range_tiers": [(0.3, 1.5, 12), (0, 2.5, 9)],
            "gt_tiers": [(0, 5)],
        },
        "volume": {"tiers": [(2.0, 15), (1.5, 12), (1.2, 8), (1.0, 3)]},
        "adx": {"tiers": [(30, 12), (22, 9), (18, 5)]},
        "bb": {"tiers": [(0.15, 0.45, 8), (0.05, 0.6, 5), (0, 0.8, 2)]},
        "cmf": {"tiers": [(0.10, 14), (0.05, 10), (0, 6)]},
        "mfi": {"tiers": [(32, 50, 12), (22, 60, 8), (18, 65, 4)]},
        "di": {"tiers": [(10, 10), (5, 7), (0, 4)]},
        "rsi_quality": {"tiers": [(35, 45, 5), (30, 50, 3)], "default": 1},
    },
}


# ═══════════════════════════════════════════════════════════════
#  SWING 2-3 DAY CONFIGURATION
#
#  9-Factor Smart Confluence:
#    Gates: EMA9/21 alignment + RSI zone + Supertrend direction
#    Scoring (0–100): EMA50 spread, Volume ratio, ADX, CMF, MFI,
#      Bollinger %B, Supertrend distance, DI diff, RSI quality
# ═══════════════════════════════════════════════════════════════

SWING_CONFIG = {
    "name": "Swing",
    "required_columns": [
        "RSI", "EMA9", "EMA21", "EMA50", "Vol_Ratio", "ADX",
        "ST_Direction", "Supertrend", "CMF", "MFI", "BB_PctB",
        "DI_Plus", "DI_Minus",
    ],

    # ── BUY side ──
    "buy": {
        "gates": {"rsi": (40, 72)},

        # EMA50 spread — top tier has upper bound (2 < spread < 6)
        "ema50": {
            "range_tiers": [(2, 6, 15)],
            "gt_tiers": [(1, 11), (0.3, 7)],
            "base": 3,
        },
        # Volume (relaxed for swing)
        "volume": {"tiers": [(2.0, 12), (1.3, 9), (1.0, 5)]},
        # ADX (relaxed)
        "adx": {"tiers": [(30, 12), (22, 9), (18, 5)]},
        # CMF — heavy weight for swing
        "cmf": {"tiers": [(0.10, 15), (0.05, 11), (0, 6)]},
        # MFI
        "mfi": {"tiers": [(50, 68, 12), (40, 78, 8), (35, 82, 4)]},
        # Bollinger %B
        "bb": {"tiers": [(0.55, 0.8, 10), (0.4, 0.92, 6), (0.2, 1.0, 2)]},
        # Supertrend distance: (close − supertrend) / close × 100
        "supertrend_dist": {
            "range_tiers": [(1, 4, 10)],
            "gt_tiers": [(0.5, 7), (0, 3)],
        },
        # DI differential
        "di": {"tiers": [(10, 8), (5, 5), (0, 3)]},
        # RSI quality bonus
        "rsi_quality": {"tiers": [(55, 64, 6), (50, 68, 4)], "default": 1},
    },

    # ── SELL side ──
    "sell": {
        "gates": {"rsi": (28, 60)},

        "ema50": {
            "range_tiers": [(2, 6, 15)],
            "gt_tiers": [(1, 11), (0.3, 7)],
            "base": 3,
        },
        "volume": {"tiers": [(2.0, 12), (1.3, 9), (1.0, 5)]},
        "adx": {"tiers": [(30, 12), (22, 9), (18, 5)]},
        "cmf": {"tiers": [(0.10, 15), (0.05, 11), (0, 6)]},
        "mfi": {"tiers": [(32, 50, 12), (22, 60, 8), (18, 65, 4)]},
        "bb": {"tiers": [(0.2, 0.45, 10), (0.08, 0.6, 6), (0, 0.8, 2)]},
        "supertrend_dist": {
            "range_tiers": [(1, 4, 10)],
            "gt_tiers": [(0.5, 7), (0, 3)],
        },
        "di": {"tiers": [(10, 8), (5, 5), (0, 3)]},
        "rsi_quality": {"tiers": [(36, 45, 6), (32, 50, 4)], "default": 1},
    },
}


# ═══════════════════════════════════════════════════════════════
#  UNIFIED SIGNAL EVALUATOR
# ═══════════════════════════════════════════════════════════════

def _score_side(row, side_cfg, is_buy):
    """Calculate the weighted confluence score for one direction (BUY or SELL).

    Each indicator's value is extracted from the row, direction-adjusted
    where needed (e.g., CMF flipped for SELL), and scored against the
    tier tables in side_cfg.

    Args:
        row:      The last row of the indicator DataFrame (pd.Series).
        side_cfg: The "buy" or "sell" sub-dict of a strategy config.
        is_buy:   True for BUY evaluation, False for SELL.

    Returns:
        Integer score (0–100+ with OI bonus applied externally).
    """
    s = 0
    close = row["Close"]
    ema9, ema50 = row["EMA9"], row["EMA50"]
    adx, vol = row["ADX"], row["Vol_Ratio"]
    bb, cmf, mfi = row["BB_PctB"], row["CMF"], row["MFI"]
    di_p, di_m = row["DI_Plus"], row["DI_Minus"]
    rsi = row["RSI"]

    # 1. EMA50 spread (conditional on trend alignment)
    if "ema50" in side_cfg:
        ema50_aligned = (close > ema50) if is_buy else (close < ema50)
        if ema50_aligned:
            spread = ((ema9 - ema50) / ema50 * 100) if is_buy else ((ema50 - ema9) / ema50 * 100)
            s += _score_range_then_gt(spread, side_cfg["ema50"])

    # 2. VWAP distance (F&O only — not present in Swing config)
    if "vwap" in side_cfg:
        vwap = float(row.get("VWAP", close))
        vd = ((close - vwap) / vwap * 100) if is_buy else ((vwap - close) / vwap * 100)
        s += _score_range_then_gt(vd, side_cfg["vwap"])

    # 3. Volume ratio
    if "volume" in side_cfg:
        s += _score_gte(vol, side_cfg["volume"]["tiers"])

    # 4. ADX trend strength
    if "adx" in side_cfg:
        s += _score_gt(adx, side_cfg["adx"]["tiers"])

    # 5. Bollinger %B (open ranges)
    if "bb" in side_cfg:
        s += _score_open_range(bb, side_cfg["bb"]["tiers"])

    # 6. CMF money flow (sign-flipped for SELL so same thresholds work)
    if "cmf" in side_cfg:
        cmf_val = cmf if is_buy else -cmf
        s += _score_gt(cmf_val, side_cfg["cmf"]["tiers"])

    # 7. MFI (closed ranges — different sweet spots for BUY vs SELL)
    if "mfi" in side_cfg:
        s += _score_closed_range(mfi, side_cfg["mfi"]["tiers"])

    # 8. DI differential (direction-adjusted)
    if "di" in side_cfg:
        di_diff = (di_p - di_m) if is_buy else (di_m - di_p)
        s += _score_gt(di_diff, side_cfg["di"]["tiers"])

    # 9. RSI quality bonus (closed ranges, with default)
    if "rsi_quality" in side_cfg:
        s += _score_closed_range(rsi, side_cfg["rsi_quality"]["tiers"],
                                 side_cfg["rsi_quality"]["default"])

    # 10. Supertrend distance (Swing only — not present in F&O config)
    if "supertrend_dist" in side_cfg:
        st = float(row["Supertrend"])
        sd = ((close - st) / close * 100) if is_buy else ((st - close) / close * 100)
        s += _score_range_then_gt(sd, side_cfg["supertrend_dist"])

    return s


def evaluate_signal(row, config):
    """Unified signal evaluator — works with any strategy config.

    Checks mandatory gates (EMA alignment, RSI zone, Supertrend direction),
    then scores the weighted confluence factors.

    Args:
        row:    The last row of the indicator DataFrame (pd.Series).
        config: Strategy config dict (FNO_CONFIG or SWING_CONFIG).

    Returns:
        (signal, score) tuple, e.g. ("BUY", 82), or None if no signal.
    """
    close = row["Close"]

    # Verify all required indicator columns are present and not NaN
    for c in config["required_columns"]:
        if pd.isna(row.get(c, np.nan)):
            return None

    ema9, ema21 = row["EMA9"], row["EMA21"]
    rsi = row["RSI"]
    st_dir = row["ST_Direction"]

    # ── BUY evaluation ──
    buy_cfg = config["buy"]
    rsi_lo, rsi_hi = buy_cfg["gates"]["rsi"]
    if (close > ema9 > ema21) and (rsi_lo <= rsi <= rsi_hi) and (st_dir == 1):
        score = _score_side(row, buy_cfg, is_buy=True)
        return ("BUY", score)

    # ── SELL evaluation ──
    sell_cfg = config["sell"]
    rsi_lo, rsi_hi = sell_cfg["gates"]["rsi"]
    if (close < ema9 < ema21) and (rsi_lo <= rsi <= rsi_hi) and (st_dir == -1):
        score = _score_side(row, sell_cfg, is_buy=False)
        return ("SELL", score)

    return None


def check_high_winrate_gates(symbol, sig, daily_df, nifty_regime=None, options_data=None):
    """Validate the 3 high-probability institutional gates for 65%+ win rate.
    
    1. Multi-Timeframe Macro Trend (Daily 200 EMA + 50 EMA Stage 2 alignment)
    2. Nifty 50 Market Direction (Nifty > VWAP for BUY)
    3. OI Wall Clearance (>1.5% room to heavy Call OI resistance)
    
    Returns:
        (passed: bool, reason: str, metadata: dict)
    """
    is_buy = (sig == "BUY")
    meta = {
        "macro_trend": "NEUTRAL",
        "nifty_aligned": True,
        "oi_cleared": True
    }
    
    # ── 1. Macro Trend Gate (Daily Chart 200 & 50 EMA) ──
    if daily_df is not None and len(daily_df) >= 50:
        d_close = float(daily_df["Close"].iloc[-1])
        d_ema50 = float(daily_df["Close"].ewm(span=50, adjust=False).mean().iloc[-1])
        d_ema200 = float(daily_df["Close"].ewm(span=200, adjust=False).mean().iloc[-1]) if len(daily_df) >= 150 else d_ema50
        
        if is_buy:
            if d_close < d_ema200 and d_close < d_ema50:
                return (False, f"Macro Trend Bearish (Daily Close {d_close:.1f} < 200 EMA {d_ema200:.1f})", meta)
            meta["macro_trend"] = "Stage 2 Bullish (Above 200/50 EMA)" if d_close > d_ema200 else "Neutral"
        else:
            if d_close > d_ema200 and d_close > d_ema50:
                return (False, f"Macro Trend Bullish (Daily Close {d_close:.1f} > 200 EMA {d_ema200:.1f})", meta)
            meta["macro_trend"] = "Stage 4 Bearish (Below 200/50 EMA)" if d_close < d_ema200 else "Neutral"
            
    # ── 2. Nifty 50 Market Regime Gate ──
    if nifty_regime:
        n_regime = nifty_regime.get("regime", "NEUTRAL")
        if is_buy and n_regime == "BEARISH":
            return (False, "Market Gate Failed — Nifty 50 is Bearish below VWAP/EMA20", meta)
        elif not is_buy and n_regime == "BULLISH":
            return (False, "Market Gate Failed — Nifty 50 is Bullish above VWAP/EMA20", meta)
        meta["nifty_aligned"] = (n_regime != ("BEARISH" if is_buy else "BULLISH"))
        
    # ── 3. Options OI Wall Clearance Gate ──
    if options_data:
        pcr = options_data.get("pcr")
        call_wall = options_data.get("call_oi_wall")
        put_wall = options_data.get("put_oi_wall")
        close = float(daily_df["Close"].iloc[-1]) if daily_df is not None and not daily_df.empty else 0
        
        if close > 0:
            if is_buy:
                # PCR check
                if pcr is not None and pcr < 0.85:
                    return (False, f"OI Gate Failed — Low PCR {pcr:.2f} (< 0.85 indicates heavy call writing)", meta)
                # Call OI Wall proximity check (must have at least 1.5% room to run)
                if call_wall and call_wall > close:
                    room_pct = (call_wall - close) / close * 100
                    if room_pct < 1.2:
                        return (False, f"OI Resistance Gate — Price too close to Call OI Wall at ₹{call_wall} ({room_pct:.1f}% room)", meta)
            else:
                if pcr is not None and pcr > 1.25:
                    return (False, f"OI Gate Failed — High PCR {pcr:.2f} (> 1.25 indicates heavy put support)", meta)
                if put_wall and put_wall < close:
                    room_pct = (close - put_wall) / close * 100
                    if room_pct < 1.2:
                        return (False, f"OI Support Gate — Price too close to Put OI Wall at ₹{put_wall} ({room_pct:.1f}% room)", meta)
                        
    return (True, "All High-Win-Rate Gates Passed ✅", meta)



# ═══════════════════════════════════════════════════════════════
#  BACKWARD-COMPATIBLE WRAPPERS
#
#  These thin wrappers preserve the original function signatures
#  used by diag_check.py and other callers.
# ═══════════════════════════════════════════════════════════════

def evaluate_fno_signal(row):
    """Evaluate F&O signal using the unified evaluator. Backward-compatible."""
    return evaluate_signal(row, FNO_CONFIG)


def evaluate_swing_signal(row):
    """Evaluate Swing signal using the unified evaluator. Backward-compatible."""
    return evaluate_signal(row, SWING_CONFIG)


# ═══════════════════════════════════════════════════════════════
#  F&O OPTIONS-DERIVED SCORING FACTORS
#
#  These factors use data from OptionsDataManager (IV, PCR, OI walls,
#  Max Pain, OI buildup rate) to enhance F&O signal quality.
#  Added on top of the existing 10-factor technical score.
# ═══════════════════════════════════════════════════════════════

FNO_OPTIONS_CONFIG = {
    # IV Percentile scoring: lower IV = cheaper options = better entry
    # Score tiers: (max_percentile, points)
    "iv_percentile": {
        "buy": {"tiers": [(30, 12), (50, 8), (70, 4), (80, 0)]},  # Low IV = good for buying options
        "sell": {"tiers": [(30, 12), (50, 8), (70, 4), (80, 0)]},
        "penalty_above": 80,  # IV percentile above this gets negative score
        "penalty_points": -8,  # Penalty for expensive options
    },
    # PCR sentiment scoring
    "pcr": {
        "buy": {"tiers": [(1.5, 10), (1.2, 8), (1.0, 5), (0.8, 2)]},   # High PCR = puts heavy = bullish
        "sell": {"tiers": [(0.5, 10), (0.6, 8), (0.7, 5), (0.85, 2)]},  # Low PCR = calls heavy = bearish (inverted)
    },
    # OI Wall proximity scoring (is price near support/resistance from OI?)
    "oi_wall": {
        # Bonus when price is bouncing off put OI wall (BUY) or call OI wall (SELL)
        "proximity_pct": 2.0,  # Within 2% of OI wall = bonus
        "bonus_points": 8,
        "between_walls_points": 4,  # Price between put and call OI walls
    },
    # Max Pain direction scoring
    "max_pain": {
        # Bonus if max pain suggests movement in trade direction
        "distance_pct_tiers": [(2.0, 6), (1.0, 4), (0.5, 2)],  # max_pain distance from CMP
    },
    # OI Buildup Rate scoring (rate of change, not just direction)
    "oi_buildup": {
        # oi_change_pct thresholds
        "strong_buildup_pct": 5.0,   # >5% OI change = aggressive
        "strong_points": 8,
        "moderate_buildup_pct": 2.0,  # >2% OI change = moderate
        "moderate_points": 4,
    },
}


def score_options_factors(close, signal_type, options_data, oi_data=None):
    """Score options-derived factors for F&O signal enhancement.
    
    Args:
        close: Current closing price
        signal_type: 'BUY' or 'SELL'
        options_data: Dict from OptionsDataManager.get_options_data()
        oi_data: Dict with {oi, prev_oi, price, prev_price} or None
    
    Returns:
        int: Options score (can be negative due to IV penalty), typically -8 to +44
    """
    if not options_data:
        return 0
    
    score = 0
    is_buy = signal_type == "BUY"
    cfg = FNO_OPTIONS_CONFIG
    
    # 1. IV Percentile scoring
    iv_pct = options_data.get("iv_percentile")
    if iv_pct is not None:
        side_key = "buy" if is_buy else "sell"
        iv_tiers = cfg["iv_percentile"][side_key]["tiers"]
        for max_pct, points in iv_tiers:
            if iv_pct <= max_pct:
                score += points
                break
        # Penalty for very expensive options
        if iv_pct > cfg["iv_percentile"]["penalty_above"]:
            score += cfg["iv_percentile"]["penalty_points"]
    
    # 2. PCR sentiment scoring
    pcr = options_data.get("pcr")
    if pcr is not None:
        if is_buy:
            # High PCR = more puts = bullish (support from put writers)
            for threshold, points in cfg["pcr"]["buy"]["tiers"]:
                if pcr >= threshold:
                    score += points
                    break
        else:
            # Low PCR = more calls = bearish (resistance from call writers)
            for threshold, points in cfg["pcr"]["sell"]["tiers"]:
                if pcr <= threshold:
                    score += points
                    break
    
    # 3. OI Wall proximity scoring
    put_wall = options_data.get("put_oi_wall")
    call_wall = options_data.get("call_oi_wall")
    if put_wall and call_wall and close > 0:
        proximity = cfg["oi_wall"]["proximity_pct"] / 100.0
        
        if is_buy:
            # Bullish: price near put OI wall (support) is good
            if abs(close - put_wall) / close <= proximity:
                score += cfg["oi_wall"]["bonus_points"]
            elif put_wall < close < call_wall:
                score += cfg["oi_wall"]["between_walls_points"]
        else:
            # Bearish: price near call OI wall (resistance) is good
            if abs(close - call_wall) / close <= proximity:
                score += cfg["oi_wall"]["bonus_points"]
            elif put_wall < close < call_wall:
                score += cfg["oi_wall"]["between_walls_points"]
    
    # 4. Max Pain direction scoring
    max_pain = options_data.get("max_pain")
    if max_pain and close > 0:
        mp_dist_pct = abs(max_pain - close) / close * 100
        mp_direction_good = (max_pain > close and is_buy) or (max_pain < close and not is_buy)
        
        if mp_direction_good:
            for dist_threshold, points in cfg["max_pain"]["distance_pct_tiers"]:
                if mp_dist_pct >= dist_threshold:
                    score += points
                    break
    
    # 5. OI Buildup Rate scoring
    if oi_data:
        curr_oi = oi_data.get("oi", 0)
        prev_oi = oi_data.get("prev_oi", 0)
        if prev_oi > 0:
            oi_change_pct = abs(curr_oi - prev_oi) / prev_oi * 100
            price_chg = oi_data.get("price", 0) - oi_data.get("prev_price", 0)
            
            # Check if buildup is in the right direction
            buildup_aligned = False
            if is_buy and curr_oi > prev_oi and price_chg > 0:  # Long buildup
                buildup_aligned = True
            elif not is_buy and curr_oi > prev_oi and price_chg < 0:  # Short buildup
                buildup_aligned = True
            
            if buildup_aligned:
                bcfg = cfg["oi_buildup"]
                if oi_change_pct >= bcfg["strong_buildup_pct"]:
                    score += bcfg["strong_points"]
                elif oi_change_pct >= bcfg["moderate_buildup_pct"]:
                    score += bcfg["moderate_points"]
    
    return score


def compute_momentum_penalty(df, is_buy):
    """Compute a momentum penalty when indicators show fading momentum.
    
    Checks for:
    - MACD histogram shrinking for 3+ candles against trade direction
    - RSI dropping/rising rapidly against trade direction
    - Volume exhaustion pattern (climax volume + reversal candle)
    
    Args:
        df: DataFrame with indicator columns (needs MACD_Hist_Bars_Shrinking, 
            RSI_Dropping, RSI_Rising, Vol_Exhaustion_Bull, Vol_Exhaustion_Bear)
        is_buy: True for BUY evaluation, False for SELL
    
    Returns:
        int: Penalty score (0 to -15, where -15 is worst momentum)
    """
    if df is None or len(df) < 3:
        return 0
    
    penalty = 0
    last = df.iloc[-1]
    
    # 1. MACD histogram shrinking penalty (-5 max)
    bars_shrinking = last.get("MACD_Hist_Bars_Shrinking", 0)
    if isinstance(bars_shrinking, (int, float)) and bars_shrinking >= 3:
        macd_hist = last.get("MACD_Hist", 0)
        # Penalty if histogram is positive but shrinking (for BUY)
        # or negative but shrinking toward zero (for SELL)
        if is_buy and isinstance(macd_hist, (int, float)) and macd_hist > 0:
            penalty -= 5
        elif not is_buy and isinstance(macd_hist, (int, float)) and macd_hist < 0:
            penalty -= 5
    
    # 2. RSI momentum penalty (-5 max)
    if is_buy and last.get("RSI_Dropping", False):
        penalty -= 5
    elif not is_buy and last.get("RSI_Rising", False):
        penalty -= 5
    
    # 3. Volume exhaustion penalty (-5 max)
    if is_buy and last.get("Vol_Exhaustion_Bear", False):
        penalty -= 5  # Bearish exhaustion candle while trying to buy
    elif not is_buy and last.get("Vol_Exhaustion_Bull", False):
        penalty -= 5  # Bullish exhaustion candle while trying to sell
    
    return max(penalty, -15)  # Cap at -15
