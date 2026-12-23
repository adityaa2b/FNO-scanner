"""
active_signal_tracker.py — Active Signal Invalidation & Reversal Engine

Tracks all emitted signals and monitors every candle close for invalidation.
Generates EXIT signals when a trade goes wrong, and REVERSE signals when
the stock flips direction with enough confluence.

This is the core module that fixes the 'scanner doesn't change its view'
problem. Previously, signals were fire-and-forget with no invalidation.

Usage:
    from active_signal_tracker import ActiveSignalTracker
    tracker = ActiveSignalTracker()
    tracker.track_signal(signal_data)
    result = tracker.check_invalidation(symbol, current_row, df, oi_data, options_data)
    # result: None | ("EXIT", reason_str) | ("REVERSE", new_direction, score)
"""

import logging
import threading
from datetime import datetime

logger = logging.getLogger(__name__)


class ActiveSignalTracker:
    def __init__(self, scanner_type="FNO"):
        """
        Args:
            scanner_type: 'FNO' or 'Swing' — affects invalidation thresholds
        """
        self._active = {}  # symbol -> signal_data dict (from _emit_signal)
        self._scanner_type = scanner_type
        self._lock = threading.Lock()

    def track_signal(self, signal_data: dict):
        symbol = signal_data.get("Stock")
        if not symbol:
            return
            
        # Copy the dict so we can safely mutate it
        tracked_data = dict(signal_data)
        
        # Add tracking metadata
        tracked_data["entry_time"] = datetime.now().strftime("%H:%M:%S")
        tracked_data["entry_iv"] = signal_data.get("entry_iv")
        tracked_data["entry_pcr"] = signal_data.get("entry_pcr")
        tracked_data["entry_oi_label"] = signal_data.get("OI_Interpretation", "N/A")
        
        with self._lock:
            self._active[symbol] = tracked_data
            
        sig = tracked_data.get("Signal", "UNKNOWN")
        entry = tracked_data.get("Entry", 0)
        logger.info(f"Tracking {sig} signal for {symbol} @ entry {entry}")

    def has_active_signal(self, symbol: str) -> bool:
        with self._lock:
            return symbol in self._active

    def get_active_signal(self, symbol: str) -> dict | None:
        with self._lock:
            return self._active.get(symbol)

    def clear_signal(self, symbol: str):
        with self._lock:
            if symbol in self._active:
                del self._active[symbol]
                logger.info(f"Cleared signal tracking for {symbol}")

    def check_invalidation(self, symbol, current_row, df, oi_data=None, options_data=None):
        signal = self.get_active_signal(symbol)
        if not signal:
            return None
            
        sig_type = signal.get("Signal")
        if not sig_type:
            return None
            
        close = current_row.get('Close')
        if close is None:
            return None

        entry = signal.get("Entry", 0)
        atr = signal.get("ATR", 0)

        # ── Trailing SL Logic ──
        # Move SL to breakeven after 1.5× ATR profit, then trail further
        if entry and atr and atr > 0:
            from live_config import (
                TRAILING_SL_ACTIVATION_ATR, TRAILING_SL_BREAKEVEN_ATR,
                TRAILING_SL_STEP2_ATR, TRAILING_SL_STEP2_OFFSET_ATR,
            )
            if sig_type == "BUY":
                profit_in_atr = (close - entry) / atr
            else:
                profit_in_atr = (entry - close) / atr

            current_sl = signal.get("StopLoss")
            if profit_in_atr >= TRAILING_SL_STEP2_ATR:
                # Step 2: trail SL to entry + offset
                if sig_type == "BUY":
                    new_sl = round(entry + TRAILING_SL_STEP2_OFFSET_ATR * atr, 2)
                    if current_sl is None or new_sl > current_sl:
                        with self._lock:
                            self._active[symbol]["StopLoss"] = new_sl
                        logger.info(f"[{symbol}] Trailing SL step 2: SL moved to {new_sl} (entry + {TRAILING_SL_STEP2_OFFSET_ATR}× ATR)")
                else:
                    new_sl = round(entry - TRAILING_SL_STEP2_OFFSET_ATR * atr, 2)
                    if current_sl is None or new_sl < current_sl:
                        with self._lock:
                            self._active[symbol]["StopLoss"] = new_sl
                        logger.info(f"[{symbol}] Trailing SL step 2: SL moved to {new_sl} (entry - {TRAILING_SL_STEP2_OFFSET_ATR}× ATR)")
            elif profit_in_atr >= TRAILING_SL_ACTIVATION_ATR:
                # Step 1: move SL to breakeven
                if sig_type == "BUY":
                    new_sl = round(entry + TRAILING_SL_BREAKEVEN_ATR * atr, 2)
                    if current_sl is None or new_sl > current_sl:
                        with self._lock:
                            self._active[symbol]["StopLoss"] = new_sl
                        logger.info(f"[{symbol}] Trailing SL activated: SL moved to breakeven {new_sl}")
                else:
                    new_sl = round(entry - TRAILING_SL_BREAKEVEN_ATR * atr, 2)
                    if current_sl is None or new_sl < current_sl:
                        with self._lock:
                            self._active[symbol]["StopLoss"] = new_sl
                        logger.info(f"[{symbol}] Trailing SL activated: SL moved to breakeven {new_sl}")

        # Rule 1: STOP LOSS HIT (CRITICAL)
        sl = signal.get("StopLoss")
        if sl is not None:
            if sig_type == "BUY" and close <= sl:
                return ("EXIT", f"Stop loss hit at {close}")
            elif sig_type == "SELL" and close >= sl:
                return ("EXIT", f"Stop loss hit at {close}")
                
        # Rule 2: 2-LEG ASYMMETRIC TARGET MANAGEMENT (65% at T1 + SL to Cost)
        t1 = signal.get("Target1")
        t2 = signal.get("Target2")
        t1_already_hit = signal.get("t1_hit", False)

        if t2 is not None and t1_already_hit:
            if sig_type == "BUY" and close >= t2:
                return ("EXIT", f"Target 2 reached at {close} 🎯 (Full profit booked on runner)")
            elif sig_type == "SELL" and close <= t2:
                return ("EXIT", f"Target 2 reached at {close} 🎯 (Full profit booked on runner)")

        if t1 is not None and not t1_already_hit:
            t1_reached = (sig_type == "BUY" and close >= t1) or (sig_type == "SELL" and close <= t1)
            if t1_reached:
                with self._lock:
                    self._active[symbol]["t1_hit"] = True
                    # Instantly move SL to Breakeven (Entry Cost)
                    self._active[symbol]["StopLoss"] = entry
                logger.info(f"[{symbol}] 🎯 TARGET 1 HIT at {close}! Book 65% position. SL shifted to Breakeven ₹{entry}")
                return ("TARGET_1", f"Target 1 reached at {close} 🎯 — Book 65% position | SL shifted to Breakeven ₹{entry}")
                
        # Rule 3: SUPERTREND FLIP (main Supertrend only — real trend reversal)
        st_dir = current_row.get("ST_Direction")
        if st_dir is not None:
            if sig_type == "BUY" and st_dir == -1:
                return ("EXIT", "Supertrend reversed to Bearish")
            elif sig_type == "SELL" and st_dir == 1:
                return ("EXIT", "Supertrend reversed to Bullish")

        # Rule 4: Fast Supertrend flip — REMOVED
        # Was too sensitive, flipped on 1-2 candle pullbacks (normal noise)

        # Rule 5: EMA9/21 crossover — REMOVED
        # Fires on every normal pullback, not just reversals

        # Rule 6: RSI EXTREME
        rsi = current_row.get("RSI")
        if rsi is not None:
            overbought = 80 if self._scanner_type == "FNO" else 75
            oversold = 20 if self._scanner_type == "FNO" else 25
            if sig_type == "BUY" and rsi > overbought:
                return ("EXIT", f"RSI overbought at {rsi}")
            elif sig_type == "SELL" and rsi < oversold:
                return ("EXIT", f"RSI oversold at {rsi}")
                
        # Rule 7: OI CONTRADICTION
        if oi_data and 'oi' in oi_data and 'prev_oi' in oi_data and 'price' in oi_data and 'prev_price' in oi_data:
            oi_chg = oi_data['oi'] - oi_data['prev_oi']
            price_chg = oi_data['price'] - oi_data['prev_price']
            
            oi_interp = None
            if oi_chg > 0 and price_chg > 0:
                oi_interp = "Long Buildup"
            elif oi_chg < 0 and price_chg < 0:
                oi_interp = "Long Unwinding"
            elif oi_chg > 0 and price_chg < 0:
                oi_interp = "Short Buildup"
            elif oi_chg < 0 and price_chg > 0:
                oi_interp = "Short Covering"
            
            if sig_type == "BUY":
                if oi_interp == "Short Buildup":
                    return ("EXIT", "OI shows Short Buildup — contradicts BUY")
                elif oi_interp == "Long Unwinding":
                    return ("EXIT", "OI shows Long Unwinding — longs exiting")
            elif sig_type == "SELL":
                if oi_interp == "Long Buildup":
                    return ("EXIT", "OI shows Long Buildup — contradicts SELL")
                elif oi_interp == "Short Covering":
                    return ("EXIT", "OI shows Short Covering — shorts exiting")

        # Rule 8: MACD histogram crosses zero — REMOVED
        # MACD is a lagging indicator; this fired AFTER the pullback, causing
        # exits on normal retracements within a valid trend

        # Rule 9: VOLUME EXHAUSTION
        vol_ex_bear = current_row.get("Vol_Exhaustion_Bear")
        if vol_ex_bear is not None:
            if sig_type == "BUY" and vol_ex_bear:
                return ("EXIT", "Volume exhaustion detected — potential reversal")
        
        vol_ex_bull = current_row.get("Vol_Exhaustion_Bull")
        if vol_ex_bull is not None:
            if sig_type == "SELL" and vol_ex_bull:
                return ("EXIT", "Volume exhaustion detected — potential reversal")
            
        # Rule 10: IV CRUSH WARNING
        if options_data and 'iv' in options_data and signal.get('entry_iv') is not None:
            entry_iv = signal['entry_iv']
            if entry_iv > 0:
                iv_change_pct = (options_data['iv'] - entry_iv) / entry_iv * 100
                if iv_change_pct < -20:
                    return ("EXIT", f"IV crushed by {abs(iv_change_pct):.0f}% — option losing value")
                    
        # Rule 11: PCR SHIFT
        if options_data and 'pcr' in options_data and signal.get('entry_pcr') is not None:
            pcr = options_data['pcr']
            entry_pcr = signal['entry_pcr']
            if sig_type == "BUY" and pcr < 0.5 and entry_pcr > 0.7:
                return ("EXIT", f"PCR shifted bearish to {pcr:.2f}")
            elif sig_type == "SELL" and pcr > 1.5 and entry_pcr < 1.3:
                return ("EXIT", f"PCR shifted bullish to {pcr:.2f}")

        return None

    def check_all(self, builders, current_rows, oi_data_map, options_mgr=None) -> list:
        results = []
        # Get all tracked symbols safely
        with self._lock:
            tracked_symbols = list(self._active.keys())
            
        for symbol in tracked_symbols:
            current_row = current_rows.get(symbol)
            builder = builders.get(symbol)
            if not current_row or not builder:
                continue
                
            df = builder.get_df() if hasattr(builder, 'get_df') else None
            oi_data = oi_data_map.get(symbol)
            options_data = options_mgr.get_options_data(symbol) if options_mgr else None
            
            res = self.check_invalidation(symbol, current_row, df, oi_data, options_data)
            if res:
                # Log the invalidation
                reason = res[1] if len(res) > 1 else "Unknown"
                logger.info(f"[{symbol}] Invalidation trigger: {reason}")
                results.append((symbol, res))
                
        return results
        
    def get_tracking_summary(self) -> dict:
        with self._lock:
            tracked = list(self._active.values())
            
        summary = {
            "total_tracked": len(tracked),
            "by_direction": {"BUY": 0, "SELL": 0},
            "symbols": [s.get("Stock") for s in tracked if s.get("Stock")]
        }
        
        for s in tracked:
            sig = s.get("Signal")
            if sig in summary["by_direction"]:
                summary["by_direction"][sig] += 1
                
        return summary
