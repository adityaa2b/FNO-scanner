"""
pullback_entry.py — Pullback Entry Manager for FNO Scanner

Instead of entering immediately when all indicators align (which is typically
at the END of an impulse wave), this module holds signals in a WATCH state
and triggers entry only when price pulls back to a support level (EMA9 or VWAP).

This solves the core execution gap: the scanner correctly identifies trend
direction, but entering at peak price causes the natural pullback to hit SL
before the next leg begins.

Lifecycle:
    Signal fires → watch(symbol, signal_data)
                        ↓
                State: WATCHING
                        ↓
        On each candle close: check_pullback(symbol, current_row)
            ├── Pullback to EMA9/VWAP + trend intact → ENTER
            ├── Trend broke (Supertrend flipped) → CANCELLED
            └── Exceeded max wait candles → EXPIRED

Usage:
    from pullback_entry import PullbackEntryManager
    mgr = PullbackEntryManager()

    # When signal fires:
    mgr.watch(symbol, signal_data, last_row)

    # On every candle close:
    result = mgr.check_pullback(symbol, current_row)
    if result:
        action, data = result
        if action == "ENTER":
            # data = updated signal_data with improved entry price
            emit_signal(data)
        elif action == "EXPIRED":
            # data = reason string
            log(data)
"""

import logging
import threading
from datetime import datetime

from live_config import (
    PULLBACK_MAX_WAIT_CANDLES,
    PULLBACK_EMA9_TOLERANCE_PCT,
    PULLBACK_VWAP_TOLERANCE_PCT,
    PULLBACK_TREND_MATURITY_MAX,
)

logger = logging.getLogger(__name__)


class PullbackEntryManager:
    """Manages WATCH → ENTER lifecycle for pullback-based entries."""

    def __init__(self):
        # symbol → watch_data dict
        self._watches = {}
        self._lock = threading.Lock()

    def watch(self, symbol, signal_data, last_row):
        """Register a new WATCH for a symbol.

        Args:
            symbol: Stock symbol (e.g., "RELIANCE")
            signal_data: Dict from evaluate_signal with Score, Signal, etc.
            last_row: The DataFrame row at signal time (pd.Series)

        Returns:
            True if watch was registered, False if rejected (trend too mature).
        """
        sig_type = signal_data.get("Signal", "BUY")

        # Trend maturity check: reject if the move is already exhausted
        maturity_col = "Trend_Maturity_Bull" if sig_type == "BUY" else "Trend_Maturity_Bear"
        maturity = int(last_row.get(maturity_col, 0)) if maturity_col in last_row.index else 0

        if maturity > PULLBACK_TREND_MATURITY_MAX:
            logger.info(
                f"[{symbol}] WATCH rejected — trend maturity {maturity} > "
                f"{PULLBACK_TREND_MATURITY_MAX} (move already exhausted)"
            )
            return False

        watch_data = {
            "signal_data": dict(signal_data),
            "signal_type": sig_type,
            "watch_start": datetime.now().strftime("%H:%M:%S"),
            "candles_waited": 0,
            "signal_close": float(last_row["Close"]),
            "signal_ema9": float(last_row.get("EMA9", last_row["Close"])),
            "signal_vwap": float(last_row.get("VWAP", last_row["Close"])),
            "signal_ema21": float(last_row.get("EMA21", last_row["Close"])),
        }

        with self._lock:
            self._watches[symbol] = watch_data

        logger.info(
            f"[{symbol}] WATCHING — {sig_type} signal (Score: {signal_data.get('Score', 0)}) "
            f"| Waiting for pullback to EMA9 ~{watch_data['signal_ema9']:.2f} "
            f"| Maturity: {maturity} candles"
        )
        return True

    def is_watching(self, symbol):
        """Check if a symbol is in WATCH state."""
        with self._lock:
            return symbol in self._watches

    def get_watch(self, symbol):
        """Get watch data for a symbol, or None."""
        with self._lock:
            return self._watches.get(symbol)

    def cancel_watch(self, symbol, reason="manual"):
        """Cancel a watch without triggering entry."""
        with self._lock:
            if symbol in self._watches:
                del self._watches[symbol]
                logger.info(f"[{symbol}] WATCH cancelled — {reason}")

    def check_pullback(self, symbol, current_row):
        """Check if a watched symbol has pulled back to entry level.

        Called on every candle close for symbols in WATCH state.

        Args:
            symbol: Stock symbol
            current_row: Latest indicator row (pd.Series)

        Returns:
            None — still waiting
            ("ENTER", updated_signal_data) — pullback confirmed, enter now
            ("EXPIRED", reason_string) — watch expired or trend broke
        """
        with self._lock:
            watch = self._watches.get(symbol)
            if not watch:
                return None
            # Increment candle counter
            watch["candles_waited"] += 1
            candles = watch["candles_waited"]

        sig_type = watch["signal_type"]
        close = float(current_row["Close"])
        ema9 = float(current_row.get("EMA9", close))
        ema21 = float(current_row.get("EMA21", close))
        vwap = float(current_row.get("VWAP", close))
        st_dir = current_row.get("ST_Direction")

        # ── Check 1: Has the trend broken? ──
        if sig_type == "BUY":
            trend_broken = (st_dir == -1) or (close < ema21 * 0.995)
        else:
            trend_broken = (st_dir == 1) or (close > ema21 * 1.005)

        if trend_broken:
            with self._lock:
                if symbol in self._watches:
                    del self._watches[symbol]
            reason = f"Trend broke after {candles} candles (ST_Dir={st_dir}, Close vs EMA21)"
            logger.info(f"[{symbol}] WATCH expired — {reason}")
            return ("EXPIRED", reason)

        # ── Check 2: Has the maximum wait been exceeded? ──
        if candles > PULLBACK_MAX_WAIT_CANDLES:
            with self._lock:
                if symbol in self._watches:
                    del self._watches[symbol]
            reason = f"Max wait {PULLBACK_MAX_WAIT_CANDLES} candles exceeded without pullback"
            logger.info(f"[{symbol}] WATCH expired — {reason}")
            return ("EXPIRED", reason)

        # ── Check 3: Has price pulled back to EMA9 or VWAP? ──
        ema9_tol = PULLBACK_EMA9_TOLERANCE_PCT / 100.0
        vwap_tol = PULLBACK_VWAP_TOLERANCE_PCT / 100.0

        pullback_to_ema9 = False
        pullback_to_vwap = False

        if sig_type == "BUY":
            # For BUY: price should have come DOWN to near EMA9 or VWAP
            # (close is within tolerance band of EMA9/VWAP from above)
            pullback_to_ema9 = (
                close <= ema9 * (1 + ema9_tol) and
                close >= ema9 * (1 - ema9_tol)
            )
            pullback_to_vwap = (
                close <= vwap * (1 + vwap_tol) and
                close >= vwap * (1 - vwap_tol)
            )
        else:
            # For SELL: price should have come UP to near EMA9 or VWAP
            pullback_to_ema9 = (
                close >= ema9 * (1 - ema9_tol) and
                close <= ema9 * (1 + ema9_tol)
            )
            pullback_to_vwap = (
                close >= vwap * (1 - vwap_tol) and
                close <= vwap * (1 + vwap_tol)
            )

        if not (pullback_to_ema9 or pullback_to_vwap):
            # Still waiting — no pullback yet
            level = "EMA9" if ema9 else "VWAP"
            logger.debug(
                f"[{symbol}] WATCH candle {candles}/{PULLBACK_MAX_WAIT_CANDLES} — "
                f"Close={close:.2f}, EMA9={ema9:.2f}, VWAP={vwap:.2f} — no pullback yet"
            )
            return None

        # ── Pullback confirmed! Prepare ENTER signal ──
        pullback_level = "EMA9" if pullback_to_ema9 else "VWAP"

        # Update the signal data with improved entry price
        updated_signal = dict(watch["signal_data"])
        updated_signal["Entry"] = round(close, 2)  # Enter at current price (near support)
        updated_signal["CMP"] = round(close, 2)
        updated_signal["PullbackLevel"] = pullback_level
        updated_signal["CandlesWaited"] = candles
        updated_signal["EntryType"] = "PULLBACK"
        updated_signal["Timestamp"] = datetime.now().strftime("%H:%M:%S")

        # Remove from watches
        with self._lock:
            if symbol in self._watches:
                del self._watches[symbol]

        logger.info(
            f"[{symbol}] ✅ ENTER — Pullback to {pullback_level} confirmed after "
            f"{candles} candles | Entry: {close:.2f}"
        )

        return ("ENTER", updated_signal)

    def check_all(self, builders):
        """Check all watched symbols for pullback.

        Args:
            builders: Dict of symbol → CandleBuilder

        Returns:
            List of (symbol, result) tuples where result is from check_pullback
        """
        results = []
        with self._lock:
            watched_symbols = list(self._watches.keys())

        for symbol in watched_symbols:
            builder = builders.get(symbol)
            if not builder:
                continue

            current_price = builder.get_current_price()
            if current_price is None:
                continue

            # We need the full row — but check_pullback is called from
            # _process_candle which has the full row. This method is a
            # convenience for batch checking.

        return results

    def get_watching_summary(self):
        """Get summary of all currently watched symbols."""
        with self._lock:
            watches = dict(self._watches)

        return {
            "total_watching": len(watches),
            "symbols": [
                {
                    "symbol": sym,
                    "signal": w["signal_type"],
                    "candles_waited": w["candles_waited"],
                    "max_candles": PULLBACK_MAX_WAIT_CANDLES,
                    "watch_start": w["watch_start"],
                    "target_ema9": round(w["signal_ema9"], 2),
                    "target_vwap": round(w["signal_vwap"], 2),
                }
                for sym, w in watches.items()
            ],
        }
