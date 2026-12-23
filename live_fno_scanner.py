"""
live_fno_scanner.py — Live Intraday F&O Scanner Daemon (Zerodha WebSocket)

The main scanner that runs continuously during market hours:
  1. Authenticates with Zerodha
  2. Downloads 400-day daily history for all F&O stocks
  3. Connects to WebSocket for real-time tick data
  4. Builds 5-minute candles from live ticks
  5. Re-evaluates 10-factor confluence on every candle close
  6. Sends instant Telegram alerts when signals are detected

Usage:
    python live_fno_scanner.py              # Full run
    python live_fno_scanner.py --test       # Test with 10 stocks
    python live_fno_scanner.py --no-cache   # Skip history cache

Architecture:
    WebSocket Ticks → CandleBuilder → Indicator Engine → Signal Detection → Telegram
"""

import os
import sys
import io
import time
import signal
import logging
import threading
from datetime import datetime, date, timedelta

import pandas as pd
import numpy as np

# Fix Windows console encoding
if sys.stdout.encoding != 'utf-8':
    try:
        sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
        sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8', errors='replace')
    except Exception:
        pass

from kiteconnect import KiteTicker

from live_config import (
    FNO_SYMBOLS, MIN_SCORE, WORKING_CAPITAL,
    SL_ATR_MULT, T1_ATR_MULT, T2_ATR_MULT,
    RISK_PCT, MIN_RR, CANDLE_INTERVAL_MINUTES,
    MARKET_OPEN_HOUR, MARKET_OPEN_MINUTE,
    MARKET_CLOSE_HOUR, MARKET_CLOSE_MINUTE,
    SCANNER_START_HOUR, SCANNER_START_MINUTE,
    SCANNER_STOP_HOUR, SCANNER_STOP_MINUTE,
    KITE_API_KEY, OUTPUT_DIR, LOG_DIR,
)

from kite_auth import get_kite, load_session
from instrument_map import InstrumentMap
from kite_data import KiteDataManager
from candle_builder import CandleBuilder
from kite_telegram import TelegramAlerter

from indicators import (
    add_emas, add_rsi, add_atr, add_adx, add_bollinger,
    add_vwap, add_supertrend, add_volume_analysis, add_pivots,
    add_cmf, add_mfi, find_swing_points,
)

# =================== LOGGING SETUP ===================
log_file = os.path.join(LOG_DIR, f"live_scanner_{date.today().strftime('%Y-%m-%d')}.log")
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    handlers=[
        logging.FileHandler(log_file, encoding="utf-8"),
        logging.StreamHandler(sys.stdout),
    ],
)
logger = logging.getLogger("live_fno_scanner")

# =================== OUTPUT ===================
SIGNALS_FILE = os.path.join(OUTPUT_DIR, f"live_fno_signals_{date.today().strftime('%Y-%m-%d')}.csv")


# =================== SIGNAL DETECTION (same as nse_scanner v5.0) ===================

def detect_signal(row: pd.Series) -> str | None:
    """
    10-factor institutional confluence detection.
    ALL 10 factors must agree for a signal.
    """
    close = row["Close"]

    required = ["RSI", "EMA9", "EMA21", "EMA50", "Vol_Ratio", "ADX",
                "Supertrend", "ST_Direction", "VWAP", "BB_PctB",
                "CMF", "MFI", "DI_Plus", "DI_Minus"]
    for col in required:
        if pd.isna(row.get(col, np.nan)):
            return None

    # ========== BUY CONFLUENCE (10/10) ==========
    buy_vwap   = close > row["VWAP"]
    buy_ema    = close > row["EMA9"] > row["EMA21"] > row["EMA50"]
    buy_rsi    = 50 <= row["RSI"] <= 68
    buy_adx    = row["ADX"] > 28
    buy_st     = row["ST_Direction"] == 1
    buy_vol    = row["Vol_Ratio"] >= 2.0
    buy_bb     = 0.5 < row["BB_PctB"] < 0.95
    buy_cmf    = row["CMF"] > 0.05
    buy_mfi    = 40 <= row["MFI"] <= 75
    buy_di     = row["DI_Plus"] > row["DI_Minus"]

    if all([buy_vwap, buy_ema, buy_rsi, buy_adx, buy_st,
            buy_vol, buy_bb, buy_cmf, buy_mfi, buy_di]):
        return "BUY"

    # ========== SELL CONFLUENCE (10/10) ==========
    sell_vwap  = close < row["VWAP"]
    sell_ema   = close < row["EMA9"] < row["EMA21"] < row["EMA50"]
    sell_rsi   = 32 <= row["RSI"] <= 50
    sell_adx   = row["ADX"] > 28
    sell_st    = row["ST_Direction"] == -1
    sell_vol   = row["Vol_Ratio"] >= 2.0
    sell_bb    = 0.05 < row["BB_PctB"] < 0.5
    sell_cmf   = row["CMF"] < -0.05
    sell_mfi   = 25 <= row["MFI"] <= 55
    sell_di    = row["DI_Minus"] > row["DI_Plus"]

    if all([sell_vwap, sell_ema, sell_rsi, sell_adx, sell_st,
            sell_vol, sell_bb, sell_cmf, sell_mfi, sell_di]):
        return "SELL"

    return None


# =================== SCORING (same weights as nse_scanner v5.0) ===================

def calculate_score(row: pd.Series, signal_type: str) -> int:
    """Score 0-100 based on institutional confluence strength."""
    score = 0
    close = row["Close"]

    if signal_type == "BUY":
        # VWAP distance (max 8)
        vwap_dist = (close - row["VWAP"]) / row["VWAP"] * 100
        if 0.3 < vwap_dist < 1.5: score += 8
        elif 0 < vwap_dist < 2.5: score += 5
        elif vwap_dist > 0: score += 3

        # EMA spread (max 10)
        ema_spread = ((row["EMA9"] - row["EMA50"]) / row["EMA50"]) * 100
        if 1.5 < ema_spread < 5.0: score += 10
        elif ema_spread > 0.5: score += 6
        else: score += 3

        # RSI (max 10)
        if 55 <= row["RSI"] <= 65: score += 10
        elif 50 <= row["RSI"] <= 68: score += 7

        # ADX (max 10)
        if row["ADX"] > 40: score += 10
        elif row["ADX"] > 35: score += 8
        elif row["ADX"] > 30: score += 6
        elif row["ADX"] > 28: score += 4

        # Volume (max 10)
        if row["Vol_Ratio"] >= 3.0: score += 10
        elif row["Vol_Ratio"] >= 2.5: score += 8
        elif row["Vol_Ratio"] >= 2.0: score += 6

        # Supertrend distance (max 10)
        st_dist = (close - row["Supertrend"]) / close * 100
        if 1.0 < st_dist < 3.0: score += 10
        elif st_dist > 0.5: score += 7
        else: score += 4

        # Bollinger (max 8)
        if 0.6 < row["BB_PctB"] < 0.85: score += 8
        elif 0.5 < row["BB_PctB"] < 0.95: score += 5

        # CMF (max 12)
        if row["CMF"] > 0.15: score += 12
        elif row["CMF"] > 0.10: score += 10
        elif row["CMF"] > 0.05: score += 7

        # MFI (max 10)
        if 50 <= row["MFI"] <= 70: score += 10
        elif 40 <= row["MFI"] <= 75: score += 7

        # DI Cross (max 12)
        di_spread = row["DI_Plus"] - row["DI_Minus"]
        if di_spread > 15: score += 12
        elif di_spread > 10: score += 9
        elif di_spread > 5: score += 6
        elif di_spread > 0: score += 3

    elif signal_type == "SELL":
        vwap_dist = (row["VWAP"] - close) / row["VWAP"] * 100
        if 0.3 < vwap_dist < 1.5: score += 8
        elif 0 < vwap_dist < 2.5: score += 5
        elif vwap_dist > 0: score += 3

        ema_spread = ((row["EMA50"] - row["EMA9"]) / row["EMA50"]) * 100
        if 1.5 < ema_spread < 5.0: score += 10
        elif ema_spread > 0.5: score += 6
        else: score += 3

        if 35 <= row["RSI"] <= 45: score += 10
        elif 32 <= row["RSI"] <= 50: score += 7

        if row["ADX"] > 40: score += 10
        elif row["ADX"] > 35: score += 8
        elif row["ADX"] > 30: score += 6
        elif row["ADX"] > 28: score += 4

        if row["Vol_Ratio"] >= 3.0: score += 10
        elif row["Vol_Ratio"] >= 2.5: score += 8
        elif row["Vol_Ratio"] >= 2.0: score += 6

        st_dist = (row["Supertrend"] - close) / close * 100
        if 1.0 < st_dist < 3.0: score += 10
        elif st_dist > 0.5: score += 7
        else: score += 4

        if 0.15 < row["BB_PctB"] < 0.4: score += 8
        elif 0.05 < row["BB_PctB"] < 0.5: score += 5

        if row["CMF"] < -0.15: score += 12
        elif row["CMF"] < -0.10: score += 10
        elif row["CMF"] < -0.05: score += 7

        if 30 <= row["MFI"] <= 50: score += 10
        elif 25 <= row["MFI"] <= 55: score += 7

        di_spread = row["DI_Minus"] - row["DI_Plus"]
        if di_spread > 15: score += 12
        elif di_spread > 10: score += 9
        elif di_spread > 5: score += 6
        elif di_spread > 0: score += 3

    return score


# =================== POSITION SIZING ===================

def calculate_position_size(entry: float, stop_loss: float) -> dict:
    """Calculate position size based on 2% risk rule."""
    risk_per_trade = WORKING_CAPITAL * (RISK_PCT / 100)
    risk_per_share = abs(entry - stop_loss)

    if risk_per_share <= 0:
        return {"risk_per_trade": risk_per_trade, "risk_per_share": 0,
                "suggested_qty": 0, "position_value": 0}

    suggested_qty = max(1, int(risk_per_trade / risk_per_share))

    max_position = WORKING_CAPITAL * 0.20
    position_value = suggested_qty * entry
    if position_value > max_position:
        suggested_qty = max(1, int(max_position / entry))
        position_value = suggested_qty * entry

    return {
        "risk_per_trade": round(risk_per_trade, 2),
        "risk_per_share": round(risk_per_share, 2),
        "suggested_qty": suggested_qty,
        "position_value": round(position_value, 2),
    }


# =================== LIVE SCANNER CLASS ===================

class LiveFnOScanner:
    """
    The main live scanning daemon.

    Lifecycle:
      1. authenticate()     — Login to Zerodha
      2. load_instruments()  — Map F&O symbols to tokens
      3. bootstrap_data()    — Download historical data
      4. start_websocket()   — Connect to live tick feed
      5. [Live Loop]         — Ticks → Candles → Indicators → Signals → Alerts
      6. shutdown()          — Graceful stop at market close
    """

    def __init__(self, test_mode: bool = False, use_cache: bool = True):
        self.test_mode = test_mode
        self.use_cache = use_cache

        self.kite = None
        self.imap = None
        self.data_mgr = None
        self.alerter = TelegramAlerter()
        self.kws = None

        # Symbol → CandleBuilder
        self.builders: dict[str, CandleBuilder] = {}

        # Token → Symbol lookup (for WebSocket callbacks)
        self.token_to_symbol: dict[int, str] = {}
        self.symbol_to_token: dict[str, int] = {}

        # Track signals emitted today
        self.signals_today: list[dict] = []
        self._running = False

        # F&O symbols to scan
        self.symbols = FNO_SYMBOLS[:10] if test_mode else FNO_SYMBOLS

    # =================== STARTUP SEQUENCE ===================

    def authenticate(self):
        """Step 1: Authenticate with Zerodha."""
        logger.info("Step 1/4: Authenticating with Zerodha...")
        self.kite = get_kite()
        if self.kite is None:
            raise RuntimeError("Failed to authenticate with Zerodha. Run kite_auth.py first.")
        logger.info("✅ Authentication successful.")

    def load_instruments(self):
        """Step 2: Load instrument map and resolve F&O tokens."""
        logger.info("Step 2/4: Loading instrument map...")
        self.imap = InstrumentMap(self.kite)
        self.data_mgr = KiteDataManager(self.kite, self.imap)

        # Map symbols to tokens
        fno_map = self.imap.get_fno_tokens(self.symbols)
        self.symbol_to_token = fno_map
        self.token_to_symbol = {v: k for k, v in fno_map.items()}

        logger.info(f"✅ Mapped {len(fno_map)}/{len(self.symbols)} F&O symbols to tokens.")

        # Update symbols list to only include mapped ones
        self.symbols = list(fno_map.keys())

    def bootstrap_data(self):
        """Step 3: Download historical data for all F&O stocks."""
        logger.info("Step 3/4: Bootstrapping historical data...")

        # Download daily history for all symbols
        history = self.data_mgr.bulk_download_daily(
            self.symbols, days=400, use_cache=self.use_cache
        )

        # Create CandleBuilder for each symbol
        for symbol in self.symbols:
            daily_df = history.get(symbol)
            if daily_df is None or daily_df.empty or len(daily_df) < 60:
                logger.warning(f"Insufficient data for {symbol}, skipping.")
                continue

            # Try to get today's intraday data
            intraday_df = None
            try:
                intraday_df = self.data_mgr.get_intraday_history(
                    symbol, interval="5minute", days=1
                )
            except Exception as e:
                logger.debug(f"No intraday data for {symbol}: {e}")

            builder = CandleBuilder(
                symbol=symbol,
                daily_df=daily_df,
                intraday_df=intraday_df,
                interval_minutes=CANDLE_INTERVAL_MINUTES,
                on_candle_close=self._on_candle_close,
            )
            self.builders[symbol] = builder

        logger.info(f"✅ Bootstrapped {len(self.builders)} instruments with historical data.")

    def start_websocket(self):
        """Step 4: Connect to Zerodha WebSocket for live ticks."""
        logger.info("Step 4/4: Connecting to WebSocket...")

        access_token = load_session()
        if not access_token:
            raise RuntimeError("No valid access token. Run kite_auth.py first.")

        self.kws = KiteTicker(KITE_API_KEY, access_token)

        # Get list of tokens to subscribe
        tokens = list(self.token_to_symbol.keys())

        def on_ticks(ws, ticks):
            """Process incoming ticks."""
            for tick in ticks:
                token = tick.get("instrument_token")
                symbol = self.token_to_symbol.get(token)
                if symbol and symbol in self.builders:
                    ltp = tick.get("last_price", 0)
                    volume = tick.get("volume_traded", 0) or tick.get("volume", 0)
                    timestamp = tick.get("exchange_timestamp") or datetime.now()

                    self.builders[symbol].on_tick(
                        ltp=ltp, volume=volume, timestamp=timestamp
                    )

        def on_connect(ws, response):
            """Subscribe to instruments on connection."""
            logger.info(f"WebSocket connected! Subscribing to {len(tokens)} instruments...")
            ws.subscribe(tokens)
            ws.set_mode(ws.MODE_QUOTE, tokens)
            logger.info("✅ WebSocket subscribed and streaming.")

            # Send startup notification
            self.alerter.send_startup_alert(len(tokens))

        def on_close(ws, code, reason):
            """Handle connection close."""
            logger.warning(f"WebSocket closed: {code} — {reason}")
            if self._running:
                logger.info("Attempting to reconnect...")

        def on_error(ws, code, reason):
            """Handle connection errors."""
            logger.error(f"WebSocket error: {code} — {reason}")

        self.kws.on_ticks = on_ticks
        self.kws.on_connect = on_connect
        self.kws.on_close = on_close
        self.kws.on_error = on_error

        self._running = True

        # Start market close monitor in background
        threading.Thread(target=self._market_close_monitor, daemon=True).start()

        # Start WebSocket (blocking call)
        logger.info("🔴 LIVE — Streaming market data...")
        self.kws.connect(threaded=False)

    # =================== CANDLE CLOSE CALLBACK ===================

    def _on_candle_close(self, symbol: str, daily_df: pd.DataFrame, intraday_df: pd.DataFrame):
        """
        Called when a 5-minute candle closes for any instrument.
        This is where the magic happens — full indicator recalculation + signal detection.
        """
        now = datetime.now()

        # Only scan during active hours
        if now.hour < SCANNER_START_HOUR or (now.hour == SCANNER_START_HOUR and now.minute < SCANNER_START_MINUTE):
            return
        if now.hour > SCANNER_STOP_HOUR or (now.hour == SCANNER_STOP_HOUR and now.minute > SCANNER_STOP_MINUTE):
            return

        try:
            builder = self.builders.get(symbol)
            if builder is None:
                return

            # Get the merged daily DataFrame (history + today's running data)
            df = builder.get_merged_daily_df()
            if df is None or len(df) < 60:
                return

            # Calculate all indicators
            df = add_emas(df, [9, 21, 50])
            df = add_rsi(df)
            df = add_atr(df)
            df = add_adx(df)
            df = add_bollinger(df)
            df = add_vwap(df)
            df = add_supertrend(df)
            df = add_volume_analysis(df)
            df = add_pivots(df)
            df = add_cmf(df)
            df = add_mfi(df)

            last = df.iloc[-1]

            # Detect signal
            sig = detect_signal(last)
            if sig is None:
                return

            # Calculate score
            score = calculate_score(last, sig)
            if score < MIN_SCORE:
                return

            # Calculate entry, SL, targets
            close = float(last["Close"])
            atr = float(last["ATR"])
            pivot = last.get("Pivot", close)
            swing_high, swing_low = find_swing_points(df, lookback=10)

            if sig == "BUY":
                vwap = float(last["VWAP"])
                pivot_val = float(pivot) if not pd.isna(pivot) else close
                entry = round(max(vwap, pivot_val, close * 0.998), 2)
                if entry > close * 1.005:
                    entry = round(close, 2)

                struct_sl = swing_low * 0.995
                atr_sl = entry - SL_ATR_MULT * atr
                stop_loss = round(max(struct_sl, atr_sl), 2)
                target1 = round(entry + T1_ATR_MULT * atr, 2)
                target2 = round(entry + T2_ATR_MULT * atr, 2)
            else:
                vwap = float(last["VWAP"])
                pivot_val = float(pivot) if not pd.isna(pivot) else close
                entry = round(min(vwap, pivot_val, close * 1.002), 2)
                if entry < close * 0.995:
                    entry = round(close, 2)

                struct_sl = swing_high * 1.005
                atr_sl = entry + SL_ATR_MULT * atr
                stop_loss = round(min(struct_sl, atr_sl), 2)
                target1 = round(entry - T1_ATR_MULT * atr, 2)
                target2 = round(entry - T2_ATR_MULT * atr, 2)

            # Enforce minimum R:R
            risk = abs(entry - stop_loss)
            reward1 = abs(target1 - entry)
            rr1 = round(reward1 / risk, 1) if risk > 0 else 0
            if rr1 < MIN_RR:
                return

            # Position sizing
            pos = calculate_position_size(entry, stop_loss)

            signal_data = {
                "Stock": symbol,
                "Signal": sig,
                "Score": score,
                "CMP": round(close, 2),
                "Entry": entry,
                "StopLoss": stop_loss,
                "Target1": target1,
                "Target2": target2,
                "RiskReward": rr1,
                "SuggestedQty": pos["suggested_qty"],
                "RiskPerTrade": pos["risk_per_trade"],
                "RSI": round(float(last["RSI"]), 1),
                "ADX": round(float(last["ADX"]), 1),
                "VolRatio": round(float(last["Vol_Ratio"]), 2),
                "VWAP": round(float(last["VWAP"]), 2),
                "Supertrend": "Bullish" if last["ST_Direction"] == 1 else "Bearish",
                "BB_PctB": round(float(last["BB_PctB"]), 2),
                "CMF": round(float(last["CMF"]), 3),
                "MFI": round(float(last["MFI"]), 1),
                "DI_Signal": "DI+ > DI-" if last["DI_Plus"] > last["DI_Minus"] else "DI- > DI+",
                "ATR": round(atr, 2),
                "Timestamp": now.strftime("%H:%M:%S"),
            }

            # Log the signal
            self.signals_today.append(signal_data)
            self._save_signals()

            # Print to console
            emoji = "🟢" if sig == "BUY" else "🔴"
            logger.info(
                f"\n{'='*50}\n"
                f"  {emoji} SIGNAL: {symbol} — {sig} (Score: {score})\n"
                f"  Entry: ₹{entry:,.2f} | SL: ₹{stop_loss:,.2f} | T1: ₹{target1:,.2f}\n"
                f"  R:R: 1:{rr1} | Qty: {pos['suggested_qty']}\n"
                f"{'='*50}"
            )

            # Send Telegram alert
            self.alerter.send_signal_alert(signal_data)

        except Exception as e:
            logger.error(f"Error processing candle close for {symbol}: {e}", exc_info=True)

    # =================== UTILITIES ===================

    def _save_signals(self):
        """Save today's signals to CSV."""
        if not self.signals_today:
            return
        try:
            df = pd.DataFrame(self.signals_today)
            df.to_csv(SIGNALS_FILE, index=False)
        except Exception as e:
            logger.error(f"Failed to save signals: {e}")

    def _market_close_monitor(self):
        """Background thread that shuts down the scanner at market close."""
        while self._running:
            now = datetime.now()
            # Shutdown 5 minutes after market close
            shutdown_time = now.replace(
                hour=MARKET_CLOSE_HOUR, minute=MARKET_CLOSE_MINUTE + 5,
                second=0, microsecond=0
            )
            if now >= shutdown_time:
                logger.info("🔴 Market closed. Shutting down scanner...")
                self.shutdown()
                break
            time.sleep(30)  # Check every 30 seconds

    def shutdown(self):
        """Gracefully shutdown the scanner."""
        self._running = False

        # Send shutdown notification
        self.alerter.send_shutdown_alert(len(self.signals_today))

        # Close WebSocket
        if self.kws:
            try:
                self.kws.close()
            except Exception:
                pass

        # Save final signals
        self._save_signals()

        logger.info(f"✅ Scanner shut down. Total signals today: {len(self.signals_today)}")


# =================== MAIN ===================

def main():
    test_mode = "--test" in sys.argv
    no_cache = "--no-cache" in sys.argv

    print()
    print("▓" * 60)
    print("  🔥 LIVE F&O SCANNER — Zerodha Kite Connect")
    print("  Strategy: 10-Factor Institutional Confluence")
    print(f"  Mode: {'TEST (10 stocks)' if test_mode else f'FULL ({len(FNO_SYMBOLS)} stocks)'}")
    print(f"  Date: {datetime.now().strftime('%d-%b-%Y %H:%M IST')}")
    print(f"  Capital: ₹{WORKING_CAPITAL:,} | Risk: {RISK_PCT}% per trade")
    print("▓" * 60)
    print()

    scanner = LiveFnOScanner(test_mode=test_mode, use_cache=not no_cache)

    # Handle Ctrl+C gracefully
    def signal_handler(sig, frame):
        print("\n\n⚠️  Ctrl+C detected. Shutting down gracefully...")
        scanner.shutdown()
        sys.exit(0)

    signal.signal(signal.SIGINT, signal_handler)

    try:
        scanner.authenticate()
        scanner.load_instruments()
        scanner.bootstrap_data()

        print()
        print("=" * 60)
        print("  🔴 GOING LIVE — Streaming real-time data...")
        print("  Press Ctrl+C to stop.")
        print("=" * 60)
        print()

        scanner.start_websocket()

    except KeyboardInterrupt:
        print("\n⚠️  Interrupted. Shutting down...")
        scanner.shutdown()
    except Exception as e:
        logger.error(f"Fatal error: {e}", exc_info=True)
        scanner.alerter.send_error_alert(f"Fatal error: {e}")
        scanner.shutdown()
        sys.exit(1)


if __name__ == "__main__":
    main()
