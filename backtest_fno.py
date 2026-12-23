"""
backtest_fno.py — Comprehensive Backtester for FNO Scanner Strategy

Compares OLD strategy (immediate entry, 1.2× ATR SL) vs NEW strategy
(pullback entry, 2.0× ATR SL, trend maturity filter, trailing SL)
on 1 year of historical daily data.

Usage:
    python backtest_fno.py                  # Full run (top 30 FNO stocks)
    python backtest_fno.py --stocks 10      # Limit to 10 stocks
    python backtest_fno.py --verbose        # Print every trade

Output:
    - Console summary with win rates, P&L, drawdowns
    - CSV file with all trades: data/output/backtest_results_YYYY-MM-DD.csv
    - Comparison table: OLD vs NEW strategy side by side
"""

import os
import sys
import io
import time
import warnings
from datetime import datetime, timedelta
from dataclasses import dataclass, field

# Fix Windows console encoding
if sys.stdout.encoding != 'utf-8':
    try:
        sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
        sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8', errors='replace')
    except Exception:
        pass

import pandas as pd
import numpy as np
import yfinance as yf

warnings.filterwarnings("ignore")

# Import the scanner's own indicator and signal engines
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from indicators import (
    add_emas, add_rsi, add_atr, add_adx, add_bollinger,
    add_vwap, add_supertrend, add_volume_analysis,
    add_cmf, add_mfi, add_trend_maturity,
)
from signal_config import evaluate_signal, FNO_CONFIG
from live_config import (
    FNO_SL_ATR_MULT, FNO_T1_ATR_MULT, FNO_T2_ATR_MULT, FNO_MIN_RR,
    PULLBACK_MAX_WAIT_CANDLES, PULLBACK_EMA9_TOLERANCE_PCT,
    PULLBACK_VWAP_TOLERANCE_PCT, PULLBACK_TREND_MATURITY_MAX,
    TRAILING_SL_ACTIVATION_ATR, TRAILING_SL_BREAKEVEN_ATR,
    TRAILING_SL_STEP2_ATR, TRAILING_SL_STEP2_OFFSET_ATR,
    FNO_MIN_SCORE, OUTPUT_DIR,
)

# Old strategy parameters (before our fixes)
OLD_SL_ATR_MULT = 1.2
OLD_T1_ATR_MULT = 2.0
OLD_T2_ATR_MULT = 3.0
OLD_MIN_RR = 1.5

# ═══════════════════════════════════════════════════════════════
#  DATA DOWNLOAD
# ═══════════════════════════════════════════════════════════════

# High-liquidity FNO stocks that are reliably available on yfinance
BACKTEST_STOCKS = [
    "RELIANCE", "TCS", "HDFCBANK", "INFY", "ICICIBANK",
    "BHARTIARTL", "SBIN", "ITC", "KOTAKBANK", "LT",
    "AXISBANK", "TATASTEEL", "SUNPHARMA", "BAJFINANCE", "HCLTECH",
    "MARUTI", "WIPRO", "TITAN", "ADANIENT", "NTPC",
    "TATAMOTORS", "POWERGRID", "ONGC", "COALINDIA", "HINDALCO",
    "JSWSTEEL", "TECHM", "INDUSINDBK", "BAJAJFINSV", "DRREDDY",
]


def download_data(symbols, period="2y"):
    """Download historical daily data from yfinance for NSE stocks."""
    print(f"\n📥 Downloading {len(symbols)} stocks from Yahoo Finance ({period})...")
    data = {}
    failed = []

    for i, sym in enumerate(symbols):
        ticker = f"{sym}.NS"
        try:
            df = yf.download(ticker, period=period, progress=False, auto_adjust=True)
            if df is not None and len(df) >= 200:
                # Handle MultiIndex columns from yfinance
                if isinstance(df.columns, pd.MultiIndex):
                    df.columns = [c[0] if isinstance(c, tuple) else c for c in df.columns]
                # Standardize column names
                df.columns = [str(c).strip() for c in df.columns]
                # Ensure we have the needed columns
                needed = {"Open", "High", "Low", "Close", "Volume"}
                if needed.issubset(set(df.columns)):
                    df = df[list(needed)].copy()
                    # Ensure numeric
                    for col in needed:
                        df[col] = pd.to_numeric(df[col], errors="coerce")
                    df = df.dropna()
                    df.index.name = "Date"
                    data[sym] = df
                    status = f"✅ ({len(df)} bars)"
                else:
                    failed.append(sym)
                    status = f"❌ missing cols: {set(df.columns)}"
            else:
                failed.append(sym)
                status = f"❌ only {len(df) if df is not None else 0} rows"
        except Exception as e:
            failed.append(sym)
            status = f"❌ {str(e)[:40]}"

        progress = f"[{i+1}/{len(symbols)}]"
        print(f"  {progress} {sym}: {status}")
        time.sleep(0.3)  # Rate limit

    print(f"\n  ✅ Downloaded {len(data)} stocks, ❌ Failed {len(failed)}")
    if failed:
        print(f"  Failed: {', '.join(failed)}")
    return data


# ═══════════════════════════════════════════════════════════════
#  INDICATOR COMPUTATION
# ═══════════════════════════════════════════════════════════════

def compute_indicators(df):
    """Compute all indicators needed for signal evaluation."""
    if len(df) < 60:
        return None
    df = df.copy()
    df = add_emas(df, [9, 21, 50])
    df = add_rsi(df)
    df = add_atr(df)
    df = add_adx(df)
    df = add_bollinger(df)
    df = add_vwap(df)
    df = add_supertrend(df)
    df = add_volume_analysis(df)
    df = add_cmf(df)
    df = add_mfi(df)
    df = add_trend_maturity(df)
    return df


# ═══════════════════════════════════════════════════════════════
#  TRADE TRACKING
# ═══════════════════════════════════════════════════════════════

@dataclass
class Trade:
    symbol: str
    signal: str  # BUY or SELL
    strategy: str  # "OLD" or "NEW"
    signal_date: str
    entry_date: str
    entry_price: float
    stop_loss: float
    target1: float
    target2: float
    atr: float
    score: int
    exit_date: str = ""
    exit_price: float = 0.0
    exit_reason: str = ""
    pnl_pct: float = 0.0
    pnl_abs: float = 0.0
    holding_days: int = 0
    max_favorable: float = 0.0  # Max favourable excursion (%)
    max_adverse: float = 0.0    # Max adverse excursion (%)
    pullback_candles: int = 0   # Candles waited for pullback (NEW only)
    pullback_level: str = ""    # EMA9 or VWAP
    trailing_sl_activated: bool = False


# ═══════════════════════════════════════════════════════════════
#  BACKTESTING ENGINE
# ═══════════════════════════════════════════════════════════════

def find_swing_low(df, idx, lookback=25):
    """Find swing low in the lookback period ending at idx."""
    start = max(0, idx - lookback)
    return float(df["Low"].iloc[start:idx + 1].min())


def find_swing_high(df, idx, lookback=25):
    """Find swing high in the lookback period ending at idx."""
    start = max(0, idx - lookback)
    return float(df["High"].iloc[start:idx + 1].max())


def run_backtest_old_strategy(symbol, df_full, min_score=70):
    """Run the OLD strategy: immediate entry, 1.2× ATR SL, no pullback."""
    trades = []
    in_trade = False
    current_trade = None

    # Need at least 200 bars of history before we start testing
    start_idx = 200
    # Test on last ~252 trading days (1 year)
    test_start = max(start_idx, len(df_full) - 252)

    for i in range(test_start, len(df_full)):
        # Compute indicators on data up to this point
        df_window = df_full.iloc[max(0, i - 200):i + 1].copy()
        df_ind = compute_indicators(df_window)
        if df_ind is None or len(df_ind) < 60:
            continue

        last = df_ind.iloc[-1]
        today_date = str(df_full.index[i].date())
        close = float(last["Close"])
        high = float(df_full["High"].iloc[i])
        low = float(df_full["Low"].iloc[i])

        # ── Manage existing trade ──
        if in_trade and current_trade is not None:
            ct = current_trade
            ct.holding_days += 1

            if ct.signal == "BUY":
                # Check SL hit (using low)
                if low <= ct.stop_loss:
                    ct.exit_date = today_date
                    ct.exit_price = ct.stop_loss
                    ct.exit_reason = "SL Hit"
                    ct.pnl_pct = (ct.exit_price - ct.entry_price) / ct.entry_price * 100
                    ct.pnl_abs = ct.exit_price - ct.entry_price
                    trades.append(ct)
                    in_trade = False
                    current_trade = None
                    continue
                # Check T1 hit (using high)
                if high >= ct.target1:
                    ct.exit_date = today_date
                    ct.exit_price = ct.target1
                    ct.exit_reason = "T1 Hit"
                    ct.pnl_pct = (ct.exit_price - ct.entry_price) / ct.entry_price * 100
                    ct.pnl_abs = ct.exit_price - ct.entry_price
                    trades.append(ct)
                    in_trade = False
                    current_trade = None
                    continue
                # Track MFE/MAE
                ct.max_favorable = max(ct.max_favorable, (high - ct.entry_price) / ct.entry_price * 100)
                ct.max_adverse = max(ct.max_adverse, (ct.entry_price - low) / ct.entry_price * 100)
                # Max holding: 10 days for intraday strategy on daily bars
                if ct.holding_days >= 10:
                    ct.exit_date = today_date
                    ct.exit_price = close
                    ct.exit_reason = "Max Hold"
                    ct.pnl_pct = (ct.exit_price - ct.entry_price) / ct.entry_price * 100
                    ct.pnl_abs = ct.exit_price - ct.entry_price
                    trades.append(ct)
                    in_trade = False
                    current_trade = None
                    continue
            else:  # SELL
                if high >= ct.stop_loss:
                    ct.exit_date = today_date
                    ct.exit_price = ct.stop_loss
                    ct.exit_reason = "SL Hit"
                    ct.pnl_pct = (ct.entry_price - ct.exit_price) / ct.entry_price * 100
                    ct.pnl_abs = ct.entry_price - ct.exit_price
                    trades.append(ct)
                    in_trade = False
                    current_trade = None
                    continue
                if low <= ct.target1:
                    ct.exit_date = today_date
                    ct.exit_price = ct.target1
                    ct.exit_reason = "T1 Hit"
                    ct.pnl_pct = (ct.entry_price - ct.exit_price) / ct.entry_price * 100
                    ct.pnl_abs = ct.entry_price - ct.exit_price
                    trades.append(ct)
                    in_trade = False
                    current_trade = None
                    continue
                ct.max_favorable = max(ct.max_favorable, (ct.entry_price - low) / ct.entry_price * 100)
                ct.max_adverse = max(ct.max_adverse, (high - ct.entry_price) / ct.entry_price * 100)
                if ct.holding_days >= 10:
                    ct.exit_date = today_date
                    ct.exit_price = close
                    ct.exit_reason = "Max Hold"
                    ct.pnl_pct = (ct.entry_price - ct.exit_price) / ct.entry_price * 100
                    ct.pnl_abs = ct.entry_price - ct.exit_price
                    trades.append(ct)
                    in_trade = False
                    current_trade = None
                    continue

        # ── Check for new signal (only if not in trade) ──
        if not in_trade:
            result = evaluate_signal(last, FNO_CONFIG)
            if result:
                sig, tech_score = result
                if tech_score >= min_score:
                    atr = float(last["ATR"])
                    # OLD entry: at close (immediate)
                    entry = close

                    if sig == "BUY":
                        swing_low = find_swing_low(df_full, i, lookback=10)
                        sl = round(max(swing_low * 0.995, entry - OLD_SL_ATR_MULT * atr), 2)
                        t1 = round(entry + OLD_T1_ATR_MULT * atr, 2)
                        t2 = round(entry + OLD_T2_ATR_MULT * atr, 2)
                    else:
                        swing_high = find_swing_high(df_full, i, lookback=10)
                        sl = round(min(swing_high * 1.005, entry + OLD_SL_ATR_MULT * atr), 2)
                        t1 = round(entry - OLD_T1_ATR_MULT * atr, 2)
                        t2 = round(entry - OLD_T2_ATR_MULT * atr, 2)

                    risk = abs(entry - sl)
                    reward = abs(t1 - entry)
                    rr = reward / risk if risk > 0 else 0
                    if rr < OLD_MIN_RR:
                        continue

                    current_trade = Trade(
                        symbol=symbol, signal=sig, strategy="OLD",
                        signal_date=today_date, entry_date=today_date,
                        entry_price=entry, stop_loss=sl,
                        target1=t1, target2=t2, atr=atr, score=tech_score,
                    )
                    in_trade = True

    # Close any open trade at the end
    if in_trade and current_trade is not None:
        ct = current_trade
        ct.exit_date = str(df_full.index[-1].date())
        ct.exit_price = float(df_full["Close"].iloc[-1])
        ct.exit_reason = "End of Data"
        if ct.signal == "BUY":
            ct.pnl_pct = (ct.exit_price - ct.entry_price) / ct.entry_price * 100
            ct.pnl_abs = ct.exit_price - ct.entry_price
        else:
            ct.pnl_pct = (ct.entry_price - ct.exit_price) / ct.entry_price * 100
            ct.pnl_abs = ct.entry_price - ct.exit_price
        trades.append(ct)

    return trades


def run_backtest_new_strategy(symbol, df_full, min_score=FNO_MIN_SCORE):
    """Run the NEW strategy: pullback entry, 2.0× ATR SL, trend maturity filter, trailing SL."""
    trades = []
    in_trade = False
    current_trade = None

    # Pullback watch state
    watching = False
    watch_data = None
    watch_candles = 0

    start_idx = 200
    test_start = max(start_idx, len(df_full) - 252)

    for i in range(test_start, len(df_full)):
        df_window = df_full.iloc[max(0, i - 200):i + 1].copy()
        df_ind = compute_indicators(df_window)
        if df_ind is None or len(df_ind) < 60:
            continue

        last = df_ind.iloc[-1]
        today_date = str(df_full.index[i].date())
        close = float(last["Close"])
        high = float(df_full["High"].iloc[i])
        low = float(df_full["Low"].iloc[i])
        atr_val = float(last.get("ATR", 0))

        # ── Manage existing trade ──
        if in_trade and current_trade is not None:
            ct = current_trade
            ct.holding_days += 1

            # Trailing SL logic
            if ct.atr > 0:
                if ct.signal == "BUY":
                    profit_in_atr = (close - ct.entry_price) / ct.atr
                    if profit_in_atr >= TRAILING_SL_STEP2_ATR:
                        new_sl = ct.entry_price + TRAILING_SL_STEP2_OFFSET_ATR * ct.atr
                        if new_sl > ct.stop_loss:
                            ct.stop_loss = round(new_sl, 2)
                            ct.trailing_sl_activated = True
                    elif profit_in_atr >= TRAILING_SL_ACTIVATION_ATR:
                        new_sl = ct.entry_price + TRAILING_SL_BREAKEVEN_ATR * ct.atr
                        if new_sl > ct.stop_loss:
                            ct.stop_loss = round(new_sl, 2)
                            ct.trailing_sl_activated = True
                else:
                    profit_in_atr = (ct.entry_price - close) / ct.atr
                    if profit_in_atr >= TRAILING_SL_STEP2_ATR:
                        new_sl = ct.entry_price - TRAILING_SL_STEP2_OFFSET_ATR * ct.atr
                        if new_sl < ct.stop_loss:
                            ct.stop_loss = round(new_sl, 2)
                            ct.trailing_sl_activated = True
                    elif profit_in_atr >= TRAILING_SL_ACTIVATION_ATR:
                        new_sl = ct.entry_price - TRAILING_SL_BREAKEVEN_ATR * ct.atr
                        if new_sl < ct.stop_loss:
                            ct.stop_loss = round(new_sl, 2)
                            ct.trailing_sl_activated = True

            if ct.signal == "BUY":
                if low <= ct.stop_loss:
                    ct.exit_date = today_date
                    ct.exit_price = ct.stop_loss
                    ct.exit_reason = "SL Hit (Trailing)" if ct.trailing_sl_activated else "SL Hit"
                    ct.pnl_pct = (ct.exit_price - ct.entry_price) / ct.entry_price * 100
                    ct.pnl_abs = ct.exit_price - ct.entry_price
                    trades.append(ct)
                    in_trade = False
                    current_trade = None
                    continue
                if high >= ct.target1:
                    ct.exit_date = today_date
                    ct.exit_price = ct.target1
                    ct.exit_reason = "T1 Hit"
                    ct.pnl_pct = (ct.exit_price - ct.entry_price) / ct.entry_price * 100
                    ct.pnl_abs = ct.exit_price - ct.entry_price
                    trades.append(ct)
                    in_trade = False
                    current_trade = None
                    continue
                ct.max_favorable = max(ct.max_favorable, (high - ct.entry_price) / ct.entry_price * 100)
                ct.max_adverse = max(ct.max_adverse, (ct.entry_price - low) / ct.entry_price * 100)
                if ct.holding_days >= 10:
                    ct.exit_date = today_date
                    ct.exit_price = close
                    ct.exit_reason = "Max Hold"
                    ct.pnl_pct = (ct.exit_price - ct.entry_price) / ct.entry_price * 100
                    ct.pnl_abs = ct.exit_price - ct.entry_price
                    trades.append(ct)
                    in_trade = False
                    current_trade = None
                    continue
            else:  # SELL
                if high >= ct.stop_loss:
                    ct.exit_date = today_date
                    ct.exit_price = ct.stop_loss
                    ct.exit_reason = "SL Hit (Trailing)" if ct.trailing_sl_activated else "SL Hit"
                    ct.pnl_pct = (ct.entry_price - ct.exit_price) / ct.entry_price * 100
                    ct.pnl_abs = ct.entry_price - ct.exit_price
                    trades.append(ct)
                    in_trade = False
                    current_trade = None
                    continue
                if low <= ct.target1:
                    ct.exit_date = today_date
                    ct.exit_price = ct.target1
                    ct.exit_reason = "T1 Hit"
                    ct.pnl_pct = (ct.entry_price - ct.exit_price) / ct.entry_price * 100
                    ct.pnl_abs = ct.entry_price - ct.exit_price
                    trades.append(ct)
                    in_trade = False
                    current_trade = None
                    continue
                ct.max_favorable = max(ct.max_favorable, (ct.entry_price - low) / ct.entry_price * 100)
                ct.max_adverse = max(ct.max_adverse, (high - ct.entry_price) / ct.entry_price * 100)
                if ct.holding_days >= 10:
                    ct.exit_date = today_date
                    ct.exit_price = close
                    ct.exit_reason = "Max Hold"
                    ct.pnl_pct = (ct.entry_price - ct.exit_price) / ct.entry_price * 100
                    ct.pnl_abs = ct.entry_price - ct.exit_price
                    trades.append(ct)
                    in_trade = False
                    current_trade = None
                    continue

        # ── Check pullback for watched symbol ──
        if watching and watch_data is not None and not in_trade:
            watch_candles += 1
            wd = watch_data
            ema9 = float(last.get("EMA9", close))
            ema21 = float(last.get("EMA21", close))
            vwap = float(last.get("VWAP", close))
            st_dir = last.get("ST_Direction")

            # Check trend broken
            if wd["signal"] == "BUY":
                trend_broken = (st_dir == -1) or (close < ema21 * 0.995)
            else:
                trend_broken = (st_dir == 1) or (close > ema21 * 1.005)

            if trend_broken or watch_candles > PULLBACK_MAX_WAIT_CANDLES:
                watching = False
                watch_data = None
                watch_candles = 0
            else:
                # Check pullback
                ema9_tol = PULLBACK_EMA9_TOLERANCE_PCT / 100.0
                vwap_tol = PULLBACK_VWAP_TOLERANCE_PCT / 100.0

                pullback_to_ema9 = (close <= ema9 * (1 + ema9_tol) and
                                    close >= ema9 * (1 - ema9_tol))
                pullback_to_vwap = (close <= vwap * (1 + vwap_tol) and
                                    close >= vwap * (1 - vwap_tol))

                if pullback_to_ema9 or pullback_to_vwap:
                    # ENTER!
                    sig = wd["signal"]
                    entry = close
                    atr = float(last["ATR"])
                    pb_level = "EMA9" if pullback_to_ema9 else "VWAP"

                    if sig == "BUY":
                        swing_low = find_swing_low(df_full, i, lookback=25)
                        sl = round(max(swing_low * 0.995, entry - FNO_SL_ATR_MULT * atr), 2)
                        t1 = round(entry + FNO_T1_ATR_MULT * atr, 2)
                        t2 = round(entry + FNO_T2_ATR_MULT * atr, 2)
                    else:
                        swing_high = find_swing_high(df_full, i, lookback=25)
                        sl = round(min(swing_high * 1.005, entry + FNO_SL_ATR_MULT * atr), 2)
                        t1 = round(entry - FNO_T1_ATR_MULT * atr, 2)
                        t2 = round(entry - FNO_T2_ATR_MULT * atr, 2)

                    risk = abs(entry - sl)
                    reward = abs(t1 - entry)
                    rr = reward / risk if risk > 0 else 0

                    if rr >= FNO_MIN_RR:
                        current_trade = Trade(
                            symbol=symbol, signal=sig, strategy="NEW",
                            signal_date=wd["signal_date"], entry_date=today_date,
                            entry_price=entry, stop_loss=sl,
                            target1=t1, target2=t2, atr=atr,
                            score=wd["score"],
                            pullback_candles=watch_candles,
                            pullback_level=pb_level,
                        )
                        in_trade = True

                    watching = False
                    watch_data = None
                    watch_candles = 0

        # ── Check for new signal (only if not in trade and not watching) ──
        if not in_trade and not watching:
            result = evaluate_signal(last, FNO_CONFIG)
            if result:
                sig, tech_score = result
                if tech_score >= min_score:
                    # Trend maturity check
                    maturity_col = "Trend_Maturity_Bull" if sig == "BUY" else "Trend_Maturity_Bear"
                    maturity = int(last.get(maturity_col, 0))
                    if maturity > PULLBACK_TREND_MATURITY_MAX:
                        continue  # Reject exhausted move

                    # Start watching for pullback
                    watching = True
                    watch_candles = 0
                    watch_data = {
                        "signal": sig,
                        "score": tech_score,
                        "signal_date": today_date,
                        "signal_close": close,
                    }

    # Close any open trade
    if in_trade and current_trade is not None:
        ct = current_trade
        ct.exit_date = str(df_full.index[-1].date())
        ct.exit_price = float(df_full["Close"].iloc[-1])
        ct.exit_reason = "End of Data"
        if ct.signal == "BUY":
            ct.pnl_pct = (ct.exit_price - ct.entry_price) / ct.entry_price * 100
            ct.pnl_abs = ct.exit_price - ct.entry_price
        else:
            ct.pnl_pct = (ct.entry_price - ct.exit_price) / ct.entry_price * 100
            ct.pnl_abs = ct.entry_price - ct.exit_price
        trades.append(ct)

    return trades


# ═══════════════════════════════════════════════════════════════
#  STATISTICS
# ═══════════════════════════════════════════════════════════════

def compute_stats(trades, strategy_name):
    """Compute comprehensive statistics for a list of trades."""
    if not trades:
        return {"Strategy": strategy_name, "Total Trades": 0}

    wins = [t for t in trades if t.pnl_pct > 0]
    losses = [t for t in trades if t.pnl_pct <= 0]

    win_pcts = [t.pnl_pct for t in wins]
    loss_pcts = [t.pnl_pct for t in losses]
    all_pcts = [t.pnl_pct for t in trades]

    sl_hits = [t for t in trades if "SL Hit" in t.exit_reason]
    t1_hits = [t for t in trades if t.exit_reason == "T1 Hit"]
    max_holds = [t for t in trades if t.exit_reason == "Max Hold"]
    trailing_sl = [t for t in trades if "Trailing" in t.exit_reason]

    # Profit factor
    gross_profit = sum(t.pnl_pct for t in wins) if wins else 0
    gross_loss = abs(sum(t.pnl_pct for t in losses)) if losses else 1

    # Max drawdown (sequential)
    cumulative = 0
    peak = 0
    max_dd = 0
    for t in trades:
        cumulative += t.pnl_pct
        peak = max(peak, cumulative)
        dd = peak - cumulative
        max_dd = max(max_dd, dd)

    # Consecutive wins/losses
    max_consec_win = 0
    max_consec_loss = 0
    curr_consec = 0
    for t in trades:
        if t.pnl_pct > 0:
            if curr_consec > 0:
                curr_consec += 1
            else:
                curr_consec = 1
            max_consec_win = max(max_consec_win, curr_consec)
        else:
            if curr_consec < 0:
                curr_consec -= 1
            else:
                curr_consec = -1
            max_consec_loss = max(max_consec_loss, abs(curr_consec))

    buy_trades = [t for t in trades if t.signal == "BUY"]
    sell_trades = [t for t in trades if t.signal == "SELL"]
    buy_wins = [t for t in buy_trades if t.pnl_pct > 0]
    sell_wins = [t for t in sell_trades if t.pnl_pct > 0]

    return {
        "Strategy": strategy_name,
        "Total Trades": len(trades),
        "Wins": len(wins),
        "Losses": len(losses),
        "Win Rate (%)": round(len(wins) / len(trades) * 100, 1),
        "Avg Win (%)": round(np.mean(win_pcts), 2) if win_pcts else 0,
        "Avg Loss (%)": round(np.mean(loss_pcts), 2) if loss_pcts else 0,
        "Best Trade (%)": round(max(all_pcts), 2),
        "Worst Trade (%)": round(min(all_pcts), 2),
        "Total P&L (%)": round(sum(all_pcts), 2),
        "Avg P&L per Trade (%)": round(np.mean(all_pcts), 2),
        "Profit Factor": round(gross_profit / gross_loss, 2) if gross_loss > 0 else 0,
        "Max Drawdown (%)": round(max_dd, 2),
        "Avg Holding Days": round(np.mean([t.holding_days for t in trades]), 1),
        "SL Hits": len(sl_hits),
        "T1 Hits": len(t1_hits),
        "Max Hold Exits": len(max_holds),
        "Trailing SL Exits": len(trailing_sl),
        "BUY Trades": len(buy_trades),
        "BUY Win Rate (%)": round(len(buy_wins) / len(buy_trades) * 100, 1) if buy_trades else 0,
        "SELL Trades": len(sell_trades),
        "SELL Win Rate (%)": round(len(sell_wins) / len(sell_trades) * 100, 1) if sell_trades else 0,
        "Max Consecutive Wins": max_consec_win,
        "Max Consecutive Losses": max_consec_loss,
        "Avg MFE (%)": round(np.mean([t.max_favorable for t in trades]), 2),
        "Avg MAE (%)": round(np.mean([t.max_adverse for t in trades]), 2),
    }


# ═══════════════════════════════════════════════════════════════
#  MAIN
# ═══════════════════════════════════════════════════════════════

def main():
    num_stocks = 30
    verbose = "--verbose" in sys.argv

    for arg in sys.argv:
        if arg.startswith("--stocks"):
            try:
                num_stocks = int(sys.argv[sys.argv.index(arg) + 1])
            except (ValueError, IndexError):
                pass

    symbols = BACKTEST_STOCKS[:num_stocks]

    print("\n" + "═" * 70)
    print("  📊 FNO SCANNER — STRATEGY BACKTESTER")
    print("  Comparing OLD (immediate entry) vs NEW (pullback entry)")
    print(f"  Period: ~1 year | Stocks: {len(symbols)}")
    print("═" * 70)

    # Download data
    stock_data = download_data(symbols)

    if not stock_data:
        print("\n❌ No data downloaded. Check your internet connection.")
        sys.exit(1)

    # Run backtests
    all_old_trades = []
    all_new_trades = []

    print(f"\n🔄 Running backtests on {len(stock_data)} stocks...")
    print(f"   OLD strategy: Immediate entry, SL={OLD_SL_ATR_MULT}× ATR, Targets={OLD_T1_ATR_MULT}×/{OLD_T2_ATR_MULT}× ATR")
    print(f"   NEW strategy: Pullback entry, SL={FNO_SL_ATR_MULT}× ATR, Targets={FNO_T1_ATR_MULT}×/{FNO_T2_ATR_MULT}× ATR")
    print()

    for idx, (sym, df) in enumerate(stock_data.items()):
        print(f"  [{idx + 1}/{len(stock_data)}] {sym}...", end=" ", flush=True)

        old_trades = run_backtest_old_strategy(sym, df)
        new_trades = run_backtest_new_strategy(sym, df)

        all_old_trades.extend(old_trades)
        all_new_trades.extend(new_trades)

        old_wins = sum(1 for t in old_trades if t.pnl_pct > 0)
        new_wins = sum(1 for t in new_trades if t.pnl_pct > 0)
        print(f"OLD: {len(old_trades)} trades ({old_wins}W) | NEW: {len(new_trades)} trades ({new_wins}W)")

    # Compute stats
    old_stats = compute_stats(all_old_trades, "OLD (Immediate)")
    new_stats = compute_stats(all_new_trades, "NEW (Pullback)")

    # ── Print Results ──
    print("\n\n" + "═" * 70)
    print("  📊 BACKTEST RESULTS — COMPARISON")
    print("═" * 70)

    # Side-by-side comparison
    keys = [k for k in old_stats if k != "Strategy"]
    print(f"\n  {'Metric':<30} {'OLD (Immediate)':>18} {'NEW (Pullback)':>18}")
    print(f"  {'─' * 30} {'─' * 18} {'─' * 18}")

    for key in keys:
        old_val = old_stats.get(key, "N/A")
        new_val = new_stats.get(key, "N/A")
        # Highlight improvements
        indicator = ""
        try:
            if key in ("Win Rate (%)", "Avg Win (%)", "Total P&L (%)", "Profit Factor",
                       "Avg P&L per Trade (%)", "T1 Hits", "Max Consecutive Wins", "Avg MFE (%)"):
                if float(new_val) > float(old_val):
                    indicator = " ✅"
            elif key in ("Avg Loss (%)", "Max Drawdown (%)", "SL Hits",
                         "Max Consecutive Losses", "Avg MAE (%)", "Worst Trade (%)"):
                if float(new_val) > float(old_val):  # Less negative = better for losses
                    indicator = " ✅"
                elif abs(float(new_val)) < abs(float(old_val)):
                    indicator = " ✅"
        except (ValueError, TypeError):
            pass

        print(f"  {key:<30} {str(old_val):>18} {str(new_val):>18}{indicator}")

    # ── Exit Reason Breakdown ──
    print(f"\n\n  📋 EXIT REASON BREAKDOWN")
    print(f"  {'─' * 66}")
    for label, trades in [("OLD", all_old_trades), ("NEW", all_new_trades)]:
        if not trades:
            continue
        reasons = {}
        for t in trades:
            r = t.exit_reason
            reasons[r] = reasons.get(r, 0) + 1
        print(f"\n  {label} Strategy:")
        for reason, count in sorted(reasons.items(), key=lambda x: -x[1]):
            pct = count / len(trades) * 100
            avg_pnl = np.mean([t.pnl_pct for t in trades if t.exit_reason == reason])
            print(f"    {reason:<25} {count:>4} ({pct:5.1f}%)  Avg P&L: {avg_pnl:+.2f}%")

    # ── Pullback Statistics (NEW only) ──
    if all_new_trades:
        pb_trades = [t for t in all_new_trades if t.pullback_candles > 0]
        if pb_trades:
            print(f"\n\n  🔄 PULLBACK ENTRY STATISTICS (NEW Strategy)")
            print(f"  {'─' * 50}")
            print(f"  Trades with pullback entry: {len(pb_trades)}/{len(all_new_trades)}")
            print(f"  Avg candles waited: {np.mean([t.pullback_candles for t in pb_trades]):.1f}")

            ema9_entries = [t for t in pb_trades if t.pullback_level == "EMA9"]
            vwap_entries = [t for t in pb_trades if t.pullback_level == "VWAP"]

            if ema9_entries:
                ema9_wr = sum(1 for t in ema9_entries if t.pnl_pct > 0) / len(ema9_entries) * 100
                print(f"  EMA9 entries: {len(ema9_entries)} (Win Rate: {ema9_wr:.1f}%)")
            if vwap_entries:
                vwap_wr = sum(1 for t in vwap_entries if t.pnl_pct > 0) / len(vwap_entries) * 100
                print(f"  VWAP entries: {len(vwap_entries)} (Win Rate: {vwap_wr:.1f}%)")

        trailing_trades = [t for t in all_new_trades if t.trailing_sl_activated]
        if trailing_trades:
            print(f"\n  Trailing SL activated: {len(trailing_trades)} trades")
            trailing_pnl = np.mean([t.pnl_pct for t in trailing_trades])
            print(f"  Avg P&L when trailing SL active: {trailing_pnl:+.2f}%")

    # ── Score Analysis ──
    print(f"\n\n  📊 SCORE ANALYSIS")
    print(f"  {'─' * 50}")
    for label, trades in [("OLD", all_old_trades), ("NEW", all_new_trades)]:
        if not trades:
            continue
        print(f"\n  {label} Strategy:")
        score_buckets = [(70, 79), (80, 89), (90, 100)]
        for lo, hi in score_buckets:
            bucket = [t for t in trades if lo <= t.score <= hi]
            if bucket:
                wr = sum(1 for t in bucket if t.pnl_pct > 0) / len(bucket) * 100
                avg = np.mean([t.pnl_pct for t in bucket])
                print(f"    Score {lo}-{hi}: {len(bucket):>3} trades | Win Rate: {wr:5.1f}% | Avg P&L: {avg:+.2f}%")

    # ── Save trades to CSV ──
    all_trades = all_old_trades + all_new_trades
    if all_trades:
        csv_path = os.path.join(OUTPUT_DIR, f"backtest_results_{datetime.now():%Y-%m-%d}.csv")
        trade_dicts = []
        for t in all_trades:
            trade_dicts.append({
                "Strategy": t.strategy, "Symbol": t.symbol, "Signal": t.signal,
                "Score": t.score, "Signal_Date": t.signal_date,
                "Entry_Date": t.entry_date, "Entry_Price": round(t.entry_price, 2),
                "StopLoss": t.stop_loss, "Target1": t.target1, "Target2": t.target2,
                "Exit_Date": t.exit_date, "Exit_Price": round(t.exit_price, 2),
                "Exit_Reason": t.exit_reason, "PnL_Pct": round(t.pnl_pct, 2),
                "PnL_Abs": round(t.pnl_abs, 2), "Holding_Days": t.holding_days,
                "Max_Favorable_Pct": round(t.max_favorable, 2),
                "Max_Adverse_Pct": round(t.max_adverse, 2),
                "ATR": t.atr, "Pullback_Candles": t.pullback_candles,
                "Pullback_Level": t.pullback_level,
                "Trailing_SL": t.trailing_sl_activated,
            })
        pd.DataFrame(trade_dicts).to_csv(csv_path, index=False)
        print(f"\n\n  💾 Trade details saved to: {csv_path}")

    # ── Verbose trade log ──
    if verbose and all_trades:
        print(f"\n\n  📝 DETAILED TRADE LOG")
        print(f"  {'─' * 100}")
        for t in sorted(all_trades, key=lambda x: x.entry_date):
            emoji = "✅" if t.pnl_pct > 0 else "❌"
            print(
                f"  {emoji} [{t.strategy}] {t.symbol:<12} {t.signal:<4} "
                f"Score:{t.score:>3} | Entry:{t.entry_price:>10.2f} on {t.entry_date} "
                f"→ Exit:{t.exit_price:>10.2f} on {t.exit_date} "
                f"| P&L:{t.pnl_pct:>+6.2f}% | {t.exit_reason}"
            )

    print("\n" + "═" * 70)
    print("  ✅ Backtest complete!")
    print("═" * 70 + "\n")


if __name__ == "__main__":
    main()
