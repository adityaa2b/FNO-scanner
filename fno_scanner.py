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
from pullback_entry import PullbackEntryManager
from options_data import OptionsDataManager
from signal_config import evaluate_signal, FNO_CONFIG, score_options_factors, compute_momentum_penalty, check_high_winrate_gates
from live_config import (
    FNO_SYMBOLS, FNO_MIN_SCORE, FNO_SL_ATR_MULT, FNO_T1_ATR_MULT, FNO_T2_ATR_MULT,
    FNO_RISK_PCT, FNO_MIN_RR, OUTPUT_DIR, LOG_DIR,
    ENABLE_PRIME_TIME_FILTER, PRIME_MORNING_START_HOUR, PRIME_MORNING_START_MIN,
    PRIME_MORNING_END_HOUR, PRIME_MORNING_END_MIN, PRIME_AFTERNOON_START_HOUR,
    PRIME_AFTERNOON_START_MIN, PRIME_AFTERNOON_END_HOUR, PRIME_AFTERNOON_END_MIN,
    ENABLE_MULTI_TIMEFRAME_GATE, ENABLE_NIFTY_REGIME_GATE, NIFTY_INDEX_SYMBOL
)
from kite_telegram import TelegramAlerter
from indicators import (
    add_emas, add_rsi, add_atr, add_adx, add_bollinger,
    add_vwap, add_supertrend, add_volume_analysis, add_pivots,
    add_cmf, add_mfi, add_macd_histogram_momentum, add_rsi_momentum,
    add_volume_exhaustion, add_candle_patterns, add_fast_supertrend,
    add_trend_maturity, find_swing_points
)

SIGNALS_FILE = os.path.join(OUTPUT_DIR, f"live_signals_{date.today():%Y-%m-%d}.csv")

logger = logging.getLogger("fno_scanner")
log_file = os.path.join(LOG_DIR, f"fno_scanner_{date.today():%Y-%m-%d}.log")
if not logger.handlers:
    fh = logging.FileHandler(log_file, encoding="utf-8")
    fh.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] %(message)s"))
    logger.addHandler(fh)


class FnOScanner(BaseScanner):
    def __init__(self, test_mode=False, use_cache=True):
        super().__init__("FNO", test_mode, use_cache)
        self.fno_set = set()
        self.tracker = ActiveSignalTracker(scanner_type="FNO")
        self.pullback_mgr = PullbackEntryManager()
        self.options_mgr = None
        self.alerter = TelegramAlerter()
        self.futures_token_to_sym = {}

    def _is_prime_time_window(self) -> bool:
        """Check if current time is within high-probability institutional volume windows."""
        if not ENABLE_PRIME_TIME_FILTER:
            return True
        now = datetime.now()
        cur_min = now.hour * 60 + now.minute
        
        morn_start = PRIME_MORNING_START_HOUR * 60 + PRIME_MORNING_START_MIN
        morn_end = PRIME_MORNING_END_HOUR * 60 + PRIME_MORNING_END_MIN
        aft_start = PRIME_AFTERNOON_START_HOUR * 60 + PRIME_AFTERNOON_START_MIN
        aft_end = PRIME_AFTERNOON_END_HOUR * 60 + PRIME_AFTERNOON_END_MIN
        
        return (morn_start <= cur_min <= morn_end) or (aft_start <= cur_min <= aft_end)

    def load_instruments(self):
        super().load_instruments()
        fno_syms = FNO_SYMBOLS[:10] if self.test_mode else FNO_SYMBOLS
        self.fno_set = set(fno_syms)

        # Map symbols using self.imap.get_fno_tokens()
        sym_map = self.imap.get_fno_tokens(list(self.fno_set))
        
        # Also resolve and subscribe to NIFTY 50 index token
        nifty_tok = self.imap.get_index_token(NIFTY_INDEX_SYMBOL)
        if nifty_tok:
            sym_map[NIFTY_INDEX_SYMBOL] = nifty_tok
            
        self.symbol_to_token = sym_map
        self.token_to_symbol = {v: k for k, v in sym_map.items()}

        # Load futures tokens for OI tracking
        fut_map = self.imap.get_futures_tokens(list(self.fno_set))
        self.futures_token_to_sym = {v: k for k, v in fut_map.items()}
        logger.info(f"Mapped {len(fut_map)} futures tokens for OI tracking + Nifty 50 Index")

        self.options_mgr = OptionsDataManager(self.kite, self.imap, self.fno_set)

    def _process_candle(self, symbol):
        if not self._is_scan_time():
            return
            
        # Nifty 50 is tracked for market regime only, not as an individual stock signal
        if symbol == NIFTY_INDEX_SYMBOL:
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
        df = add_trend_maturity(df)
        
        last = df.iloc[-1]
        
        # Get options data & Nifty market regime
        options_data = self.options_mgr.get_options_data(symbol) if self.options_mgr else {}
        oi_info = self.oi_data.get(symbol, {})
        nifty_regime = self.get_nifty_regime()

        # ── Phase 1: Check active signals for invalidation & 2-Leg Targets ──
        if self.tracker.has_active_signal(symbol):
            res = self.tracker.check_invalidation(symbol, last, df, oi_info, options_data)
            if res:
                action = res[0]
                reason = res[1] if len(res) > 1 else "Unknown"
                
                if action == "TARGET_1":
                    # Target 1 Hit — Book 65% & move SL to Breakeven
                    for s in self.signals_today:
                        if s.get("Stock") == symbol:
                            s["StopLoss"] = s.get("Entry", s.get("StopLoss"))
                            s["Status"] = "Target 1 Hit (65% Booked)"
                    self._save_signals()
                    self.broadcaster.broadcast("target1_hit", {"Stock": symbol, "Message": reason})
                    logger.info(f"[{symbol}] {reason}")
                elif action == "EXIT":
                    self.signals_today = [s for s in self.signals_today if s.get("Stock") != symbol]
                    self._save_signals()
                    self.broadcaster.broadcast("exit", {"Stock": symbol})
                    self.tracker.clear_signal(symbol)

        # ── Phase 2: Check watched symbols for pullback entry ──
        if self.pullback_mgr.is_watching(symbol):
            pb_result = self.pullback_mgr.check_pullback(symbol, last)
            if pb_result:
                action, data = pb_result
                if action == "ENTER":
                    # Pullback confirmed! Recalculate SL/targets with improved entry
                    self._emit_signal_from_pullback(symbol, data, last, df, oi_info, options_data, nifty_regime)
                elif action == "EXPIRED":
                    logger.info(f"[{symbol}] WATCH expired: {data}")
                    self.broadcaster.broadcast("watch_expired", {"Stock": symbol, "Reason": data})
            # Don't evaluate new signals while watching this symbol
            return

        # ── Prime Execution Window Filter ──
        if not self._is_prime_time_window():
            # Block new signals during opening chop (9:15-9:45) and lunch chop (11:30-13:30)
            return

        # ── Phase 3: Evaluate new signals ──
        result = evaluate_signal(last, FNO_CONFIG)
        if result:
            sig, tech_score = result
            
            # OI Bonus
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

            options_score = score_options_factors(float(last["Close"]), sig, options_data, oi_info)
            momentum_penalty = compute_momentum_penalty(df, is_buy=(sig == "BUY"))
            
            final_score = tech_score + oi_bonus + options_score + momentum_penalty
            
            if final_score >= FNO_MIN_SCORE:
                # ── Validate High-Win-Rate Institutional Gates ──
                passed, gate_reason, gate_meta = check_high_winrate_gates(
                    symbol, sig, builder.daily_df, nifty_regime, options_data
                )
                if not passed:
                    logger.info(f"[{symbol}] Signal filtered out by High-Win-Rate Gate: {gate_reason}")
                    return

                active_sig = self.tracker.get_active_signal(symbol)
                is_reversal = active_sig and active_sig.get("Signal") != sig
                if is_reversal:
                    self.tracker.clear_signal(symbol)
                    self.signals_today = [s for s in self.signals_today if s.get("Stock") != symbol]

                # Build preliminary signal data for the WATCH state
                watch_signal = {
                    "Stock": symbol, "Signal": sig, "Score": final_score,
                    "Scanner": "FNO", "OI_Interpretation": oi_label,
                    "CMP": round(float(last["Close"]), 2),
                    "ATR": round(float(last["ATR"]), 2),
                    "MacroTrend": gate_meta.get("macro_trend", "Aligned"),
                    "NiftyRegime": nifty_regime.get("regime", "Neutral"),
                }
                if options_data:
                    watch_signal["entry_iv"] = options_data.get("iv")
                    watch_signal["entry_pcr"] = options_data.get("pcr")

                # Register for pullback entry instead of immediate entry
                watched = self.pullback_mgr.watch(symbol, watch_signal, last)
                if watched:
                    self.broadcaster.broadcast("watch", {
                        "Stock": symbol, "Signal": sig, "Score": final_score,
                        "Scanner": "FNO", "CMP": round(float(last["Close"]), 2),
                        "EMA9": round(float(last.get("EMA9", 0)), 2),
                        "VWAP": round(float(last.get("VWAP", 0)), 2),
                    })
                else:
                    logger.info(f"[{symbol}] Signal rejected — trend too mature for entry")

    def _emit_signal_from_pullback(self, symbol, pullback_data, last, df, oi_info, options_data, nifty_regime=None):
        """Emit a signal after pullback confirmation — 65%+ Win Rate Execution Package."""
        sig = pullback_data.get("Signal", "BUY")
        score = pullback_data.get("Score", 0)
        oi_label = pullback_data.get("OI_Interpretation", "N/A")
        
        close = float(last["Close"])
        atr = float(last["ATR"])
        swing_high, swing_low = find_swing_points(df, lookback=25)

        # Entry = current close (which is near EMA9/VWAP after pullback)
        entry = round(close, 2)
        
        if sig == "BUY":
            sl = round(max(swing_low * 0.995, entry - FNO_SL_ATR_MULT * atr), 2)
            t1 = round(entry + FNO_T1_ATR_MULT * atr, 2)
            t2 = round(entry + FNO_T2_ATR_MULT * atr, 2)
        else:
            sl = round(min(swing_high * 1.005, entry + FNO_SL_ATR_MULT * atr), 2)
            t1 = round(entry - FNO_T1_ATR_MULT * atr, 2)
            t2 = round(entry - FNO_T2_ATR_MULT * atr, 2)

        risk = abs(entry - sl)
        reward = abs(t1 - entry)
        rr = round(reward / risk, 1) if risk > 0 else 0
        if rr < FNO_MIN_RR:
            logger.info(f"[{symbol}] Pullback ENTER skipped — R:R {rr} < {FNO_MIN_RR}")
            return

        pos = calc_position(entry, sl, FNO_RISK_PCT)
        total_qty = pos["suggested_qty"]
        t1_qty = max(1, int(total_qty * 0.65))
        t2_qty = max(0, total_qty - t1_qty)

        suggested_opt = "N/A"
        if self.imap:
            suggested_opt = self.imap.get_suggested_option(symbol, close, sig)

        n_str = nifty_regime.get("regime", "Aligned") if nifty_regime else "Aligned"
        macro_str = pullback_data.get("MacroTrend", "Stage 2 Bullish" if sig == "BUY" else "Stage 4 Bearish")

        signal_data = {
            "Stock": symbol, "Signal": sig, "Score": score, "Scanner": "FNO",
            "CMP": round(close, 2), "Entry": entry, "StopLoss": sl,
            "Target1": t1, "Target2": t2, "RiskReward": rr,
            "SuggestedQty": total_qty, "T1_Qty": t1_qty, "T2_Qty": t2_qty,
            "RiskPerTrade": pos["risk_per_trade"],
            "SuggestedOption": suggested_opt,
            "MacroTrend": macro_str, "NiftyRegime": n_str,
            "RSI": round(float(last["RSI"]), 1), "ADX": round(float(last["ADX"]), 1),
            "VolRatio": round(float(last["Vol_Ratio"]), 2),
            "VWAP": round(float(last.get("VWAP", 0)), 2),
            "Supertrend": "Bullish" if last["ST_Direction"] == 1 else "Bearish",
            "CMF": round(float(last["CMF"]), 3), "MFI": round(float(last["MFI"]), 1),
            "ATR": round(atr, 2), "Timestamp": datetime.now().strftime("%H:%M:%S"),
            "OI_Interpretation": oi_label,
            "EntryType": pullback_data.get("EntryType", "PULLBACK"),
            "PullbackLevel": pullback_data.get("PullbackLevel", "N/A"),
            "CandlesWaited": pullback_data.get("CandlesWaited", 0),
            "LastChecked": datetime.now().strftime("%H:%M:%S"),
            "Status": "Active"
        }
        
        # Add Options data
        if options_data:
            signal_data.update({
                "IV": round(options_data.get("iv", 0), 4),
                "IV_Percentile": round(options_data.get("iv_percentile", 0), 2),
                "PCR": round(options_data.get("pcr", 0), 2),
                "MaxPain": options_data.get("max_pain", 0),
                "CallOIWall": options_data.get("call_oi_wall", 0),
                "PutOIWall": options_data.get("put_oi_wall", 0),
            })
            greeks = options_data.get("greeks", {})
            signal_data.update({
                "Delta": round(greeks.get("delta", 0), 4),
                "Theta": round(greeks.get("theta", 0), 4),
            })
            signal_data["entry_iv"] = options_data.get("iv")
            signal_data["entry_pcr"] = options_data.get("pcr")

        self.signals_today = [s for s in self.signals_today if s.get("Stock") != symbol]
        self.signals_today.append(signal_data)
        self._save_signals()

        emoji = "\U0001f7e2" if sig == "BUY" else "\U0001f534"
        pb_level = pullback_data.get("PullbackLevel", "?")
        candles = pullback_data.get("CandlesWaited", 0)
        logger.info(
            f"\n{'='*50}\n  {emoji} [FNO] {symbol} — {sig} (Score: {score})"
            f"\n  ✅ PULLBACK ENTRY — {pb_level} after {candles} candles"
            f"\n  Entry: {entry} | SL: {sl} | T1: {t1} | R:R: 1:{rr}"
            f"\n{'='*50}"
        )

        self.broadcaster.broadcast("signal", signal_data)
        self.tracker.track_signal(signal_data)
        # Telegram alert — only for ENTER signals (not WATCH)
        self.alerter.send_signal_alert(signal_data)

    def _emit_signal(self, symbol, sig, score, last, df, oi_label, options_data):
        close = float(last["Close"])
        atr = float(last["ATR"])
        swing_high, swing_low = find_swing_points(df, lookback=10)

        vwap = float(last.get("VWAP", close))
        if sig == "BUY":
            entry = round(max(vwap, close * 0.998), 2)
            if entry > close * 1.005: entry = round(close, 2)
            sl = round(max(swing_low * 0.995, entry - FNO_SL_ATR_MULT * atr), 2)
            t1 = round(entry + FNO_T1_ATR_MULT * atr, 2)
            t2 = round(entry + FNO_T2_ATR_MULT * atr, 2)
        else:
            entry = round(min(vwap, close * 1.002), 2)
            if entry < close * 0.995: entry = round(close, 2)
            sl = round(min(swing_high * 1.005, entry + FNO_SL_ATR_MULT * atr), 2)
            t1 = round(entry - FNO_T1_ATR_MULT * atr, 2)
            t2 = round(entry - FNO_T2_ATR_MULT * atr, 2)

        risk = abs(entry - sl)
        reward = abs(t1 - entry)
        rr = round(reward / risk, 1) if risk > 0 else 0
        if rr < FNO_MIN_RR: return

        pos = calc_position(entry, sl, FNO_RISK_PCT)

        suggested_opt = "N/A"
        if self.imap:
            suggested_opt = self.imap.get_suggested_option(symbol, close, sig)

        signal_data = {
            "Stock": symbol, "Signal": sig, "Score": score, "Scanner": "FNO",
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
        
        # Add Options data
        if options_data:
            signal_data.update({
                "IV": round(options_data.get("iv", 0), 4),
                "IV_Percentile": round(options_data.get("iv_percentile", 0), 2),
                "PCR": round(options_data.get("pcr", 0), 2),
                "MaxPain": options_data.get("max_pain", 0),
                "CallOIWall": options_data.get("call_oi_wall", 0),
                "PutOIWall": options_data.get("put_oi_wall", 0),
            })
            greeks = options_data.get("greeks", {})
            signal_data.update({
                "Delta": round(greeks.get("delta", 0), 4),
                "Theta": round(greeks.get("theta", 0), 4),
            })
            signal_data["entry_iv"] = options_data.get("iv")
            signal_data["entry_pcr"] = options_data.get("pcr")

        self.signals_today = [s for s in self.signals_today if s.get("Stock") != symbol]
        self.signals_today.append(signal_data)
        self._save_signals()

        emoji = "\U0001f7e2" if sig == "BUY" else "\U0001f534"
        oi_tag = f" | OI: {oi_label}" if oi_label != "N/A" else ""
        logger.info(f"\n{'='*50}\n  {emoji} [FNO] {symbol} - {sig} (Score: {score}){oi_tag}\n"
            f"  Entry: {entry} | SL: {sl} | T1: {t1} | R:R: 1:{rr}\n{'='*50}")

        self.broadcaster.broadcast("signal", signal_data)
        self.tracker.track_signal(signal_data)
        self.alerter.send_signal_alert(signal_data)

    def _pre_connect_hook(self):
        """Start options data background refresh before WebSocket blocks."""
        if self.options_mgr:
            self.options_mgr.start_background_refresh()
            logger.info("Options data background refresh started")

    def shutdown(self):
        if self.options_mgr:
            self.options_mgr.stop()
        super().shutdown()


def main():
    test = "--test" in sys.argv
    no_cache = "--no-cache" in sys.argv
    
    print("\n" + "=" * 60)
    print("  F&O INTRADAY SCANNER")
    print(f"  Mode: {'TEST' if test else 'FULL'}")
    print(f"  Features: 10-Factor Technical + Pullback Entry + Trailing SL")
    print(f"  SL: {FNO_SL_ATR_MULT}× ATR | Targets: {FNO_T1_ATR_MULT}×/{FNO_T2_ATR_MULT}× ATR")
    print(f"  Date: {datetime.now():%d-%b-%Y %H:%M IST}")
    print("=" * 60)
    
    scanner = FnOScanner(test_mode=test, use_cache=not no_cache)
    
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
