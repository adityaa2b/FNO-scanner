import os
import sys
import time
import signal
import logging
from datetime import datetime, date

import pandas as pd
import numpy as np

from scanner_common import BaseScanner, SignalBroadcaster, calc_position, load_nse500_symbols, _INDICATOR_WINDOW
from active_signal_tracker import ActiveSignalTracker
from signal_config import evaluate_signal, SWING_CONFIG, compute_momentum_penalty
from live_config import (
    SWING_MIN_SCORE, SWING_SL_ATR_MULT, SWING_T1_ATR_MULT, SWING_T2_ATR_MULT,
    SWING_RISK_PCT, SWING_MIN_RR, SWING_MAX_SL_PCT, OUTPUT_DIR, LOG_DIR
)
from kite_telegram import TelegramAlerter
from indicators import (
    add_emas, add_rsi, add_atr, add_adx, add_bollinger,
    add_vwap, add_supertrend, add_volume_analysis, add_pivots,
    add_cmf, add_mfi, add_macd_histogram_momentum, add_rsi_momentum,
    add_volume_exhaustion, add_candle_patterns, add_fast_supertrend,
    find_swing_points
)

SIGNALS_FILE = os.path.join(OUTPUT_DIR, f"live_signals_{date.today():%Y-%m-%d}.csv")

logger = logging.getLogger("swing_scanner")
log_file = os.path.join(LOG_DIR, f"swing_scanner_{date.today():%Y-%m-%d}.log")
if not logger.handlers:
    fh = logging.FileHandler(log_file, encoding="utf-8")
    fh.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] %(message)s"))
    logger.addHandler(fh)


class SwingScanner(BaseScanner):
    def __init__(self, test_mode=False, use_cache=True):
        super().__init__("Swing", test_mode, use_cache)
        self.swing_set = set()
        self.tracker = ActiveSignalTracker(scanner_type="Swing")
        self.alerter = TelegramAlerter()

    def load_instruments(self):
        super().load_instruments()
        nse500_syms = load_nse500_symbols()
        swing_syms = nse500_syms[:20] if self.test_mode else nse500_syms
        
        self.swing_set = set(swing_syms)

        # Map using imap.get_fno_tokens (as required, though they are equity tokens)
        sym_map = self.imap.get_fno_tokens(list(self.swing_set))
        self.symbol_to_token = sym_map
        self.token_to_symbol = {v: k for k, v in sym_map.items()}

        logger.info(f"Mapped {len(sym_map)} equity tokens for Swing scanning")

    def _process_candle(self, symbol):
        if not self._is_scan_time():
            return

        builder = self.builders.get(symbol)
        if not builder:
            return
        df = builder.get_merged_daily_df()
        if df is None or len(df) < 60:
            return

        if len(df) > _INDICATOR_WINDOW:
            df = df.iloc[-_INDICATOR_WINDOW:].copy()

        # Compute indicators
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
        
        # New indicators
        df = add_macd_histogram_momentum(df)
        df = add_rsi_momentum(df)
        df = add_volume_exhaustion(df)
        df = add_candle_patterns(df)
        df = add_fast_supertrend(df)
        
        last = df.iloc[-1]
        
        oi_info = self.oi_data.get(symbol, {})

        # Active Signals Check
        if self.tracker.has_active_signal(symbol):
            # No options_data for Swing
            res = self.tracker.check_invalidation(symbol, last, df, oi_info, options_data=None)
            if res:
                action = res[0]
                reason = res[1] if len(res) > 1 else "Unknown"
                
                if action == "EXIT":
                    # Remove suggestion from active signals and CSV
                    self.signals_today = [s for s in self.signals_today if s.get("Stock") != symbol]
                    self._save_signals()
                    self.broadcaster.broadcast("exit", {"Stock": symbol})
                    self.tracker.clear_signal(symbol)
                elif action == "REVERSE":
                    pass

        # Evaluate new signal
        result = evaluate_signal(last, SWING_CONFIG)
        if result:
            sig, tech_score = result
            
            # OI Bonus only if symbol happens to be in FNO list and oi_data available
            oi_bonus = 0
            oi_label = "N/A"
            if oi_info.get("oi") and oi_info.get("prev_oi"):
                oi_chg = oi_info["oi"] - oi_info["prev_oi"]
                price_chg = oi_info.get("price", 0) - oi_info.get("prev_price", 0)
                if oi_chg > 0 and price_chg > 0:
                    oi_label = "Long Buildup"
                    if sig == "BUY": oi_bonus = 10
                elif oi_chg > 0 and price_chg < 0:
                    oi_label = "Short Buildup"
                    if sig == "SELL": oi_bonus = 10
                elif oi_chg < 0 and price_chg > 0:
                    oi_label = "Short Covering"
                    if sig == "BUY": oi_bonus = 4
                elif oi_chg < 0 and price_chg < 0:
                    oi_label = "Long Unwinding"
                    if sig == "SELL": oi_bonus = 4

            momentum_penalty = compute_momentum_penalty(df, is_buy=(sig == "BUY"))
            
            final_score = tech_score + oi_bonus + momentum_penalty
            
            if final_score >= SWING_MIN_SCORE:
                active_sig = self.tracker.get_active_signal(symbol)
                is_reversal = active_sig and active_sig.get("Signal") != sig
                if is_reversal:
                    self.tracker.clear_signal(symbol)
                    # Remove old suggestion from signals_today CSV before emitting new suggestion
                    self.signals_today = [s for s in self.signals_today if s.get("Stock") != symbol]
                    
                self._emit_signal(symbol, sig, final_score, last, df, oi_label)

    def _emit_signal(self, symbol, sig, score, last, df, oi_label):
        close = float(last["Close"])
        atr = float(last["ATR"])
        # Swing lookback is 15
        swing_high, swing_low = find_swing_points(df, lookback=15)

        if sig == "BUY":
            entry = round(min(close, float(last["EMA9"]) * 1.002), 2)
            if entry > close * 1.005: entry = round(close, 2)
            sl = round(max(swing_low * 0.995, entry - SWING_SL_ATR_MULT * atr), 2)
            t1 = round(entry + SWING_T1_ATR_MULT * atr, 2)
            t2 = round(entry + SWING_T2_ATR_MULT * atr, 2)
        else:
            entry = round(max(close, float(last["EMA9"]) * 0.998), 2)
            if entry < close * 0.995: entry = round(close, 2)
            sl = round(min(swing_high * 1.005, entry + SWING_SL_ATR_MULT * atr), 2)
            t1 = round(entry - SWING_T1_ATR_MULT * atr, 2)
            t2 = round(entry - SWING_T2_ATR_MULT * atr, 2)

        sl_pct = abs(entry - sl) / entry * 100
        if sl_pct > SWING_MAX_SL_PCT: return

        risk = abs(entry - sl)
        reward = abs(t1 - entry)
        rr = round(reward / risk, 1) if risk > 0 else 0
        if rr < SWING_MIN_RR: return

        pos = calc_position(entry, sl, SWING_RISK_PCT)

        suggested_opt = "N/A"

        signal_data = {
            "Stock": symbol, "Signal": sig, "Score": score, "Scanner": "Swing",
            "CMP": round(close, 2), "Entry": entry, "StopLoss": sl,
            "Target1": t1, "Target2": t2, "RiskReward": rr,
            "SuggestedQty": pos["suggested_qty"], "RiskPerTrade": pos["risk_per_trade"],
            "SuggestedOption": suggested_opt,
            "RSI": round(float(last["RSI"]), 1), "ADX": round(float(last["ADX"]), 1),
            "VolRatio": round(float(last["Vol_Ratio"]), 2),
            "VWAP": round(float(last.get("VWAP", 0)), 2),
            "Supertrend": "Bullish" if last["ST_Direction"] == 1 else "Bearish",
            "CMF": round(float(last["CMF"]), 3), "MFI": round(float(last["MFI"]), 1),
            "ATR": round(atr, 2), "Timestamp": datetime.now().strftime("%H:%M:%S"),
            "OI_Interpretation": oi_label,
            "LastChecked": datetime.now().strftime("%H:%M:%S"),
            "Status": "Active"
        }

        self.signals_today = [s for s in self.signals_today if s.get("Stock") != symbol]
        self.signals_today.append(signal_data)
        self._save_signals()

        emoji = "\U0001f7e2" if sig == "BUY" else "\U0001f534"
        oi_tag = f" | OI: {oi_label}" if oi_label != "N/A" else ""
        logger.info(f"\n{'='*50}\n  {emoji} [Swing] {symbol} - {sig} (Score: {score}){oi_tag}\n"
            f"  Entry: {entry} | SL: {sl} | T1: {t1} | R:R: 1:{rr}\n{'='*50}")

        self.broadcaster.broadcast("signal", signal_data)
        self.tracker.track_signal(signal_data)
        
        self.alerter.send_signal_alert(signal_data)


def main():
    test = "--test" in sys.argv
    no_cache = "--no-cache" in sys.argv
    
    print("\n" + "=" * 60)
    print("  SWING 2-3 DAY SCANNER")
    print(f"  Mode: {'TEST' if test else 'FULL'}")
    print(f"  Features: 9-Factor Technical + Active Tracking")
    print(f"  Date: {datetime.now():%d-%b-%Y %H:%M IST}")
    print("=" * 60)
    
    scanner = SwingScanner(test_mode=test, use_cache=not no_cache)
    
    def sig_handler(s, f):
        print("\nShutting down...")
        scanner.shutdown()
        os._exit(0)
    signal.signal(signal.SIGINT, sig_handler)
    
    try:
        scanner.start()
    except KeyboardInterrupt:
        scanner.shutdown()
    except Exception as e:
        logger.error(f"Fatal: {e}", exc_info=True)
        scanner.shutdown()
        sys.exit(1)

if __name__ == "__main__":
    main()
