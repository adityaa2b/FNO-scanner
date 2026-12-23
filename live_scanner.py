"""
live_scanner.py — Unified Live Scanner (F&O + Swing) with Dashboard WebSocket

Runs both scanners on the same WebSocket feed and broadcasts signals
to the React dashboard via a local WebSocket server.

Usage:
    python live_scanner.py              # Full run
    python live_scanner.py --test       # Test with 10 stocks
"""

import os, sys, io, time, json, signal, threading, asyncio, logging, queue
from datetime import datetime, date, timedelta

import pandas as pd
import numpy as np
import websockets

if sys.stdout.encoding != 'utf-8':
    try:
        sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
        sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8', errors='replace')
    except Exception:
        pass

from kiteconnect import KiteTicker

from live_config import (
    FNO_SYMBOLS, WORKING_CAPITAL, CANDLE_INTERVAL_MINUTES, SYMBOL_FILE,
    FNO_MIN_SCORE, FNO_SL_ATR_MULT, FNO_T1_ATR_MULT, FNO_T2_ATR_MULT,
    FNO_RISK_PCT, FNO_MIN_RR,
    SWING_MIN_SCORE, SWING_SL_ATR_MULT, SWING_T1_ATR_MULT, SWING_T2_ATR_MULT,
    SWING_RISK_PCT, SWING_MIN_RR, SWING_MAX_SL_PCT,
    SCANNER_START_HOUR, SCANNER_START_MINUTE,
    SCANNER_STOP_HOUR, SCANNER_STOP_MINUTE,
    MARKET_CLOSE_HOUR, MARKET_CLOSE_MINUTE,
    KITE_API_KEY, OUTPUT_DIR, LOG_DIR,
    DASHBOARD_WS_HOST, DASHBOARD_WS_PORT,
)
from kite_auth import get_kite, load_session
from instrument_map import InstrumentMap
from kite_data import KiteDataManager
from candle_builder import CandleBuilder
from indicators import (
    add_emas, add_rsi, add_atr, add_adx, add_bollinger,
    add_vwap, add_supertrend, add_volume_analysis, add_pivots,
    add_cmf, add_mfi, find_swing_points,
)
from signal_config import evaluate_signal, FNO_CONFIG, SWING_CONFIG

log_file = os.path.join(LOG_DIR, f"live_scanner_{date.today():%Y-%m-%d}.log")
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.FileHandler(log_file, encoding="utf-8"), logging.StreamHandler(sys.stdout)])
logger = logging.getLogger("live_scanner")
logging.getLogger("websockets").setLevel(logging.CRITICAL)

SIGNALS_FILE = os.path.join(OUTPUT_DIR, f"live_signals_{date.today():%Y-%m-%d}.csv")


def load_nse500_symbols():
    """Load NSE 500 symbols from CSV."""
    try:
        df = pd.read_csv(SYMBOL_FILE)
        return df["Symbol"].tolist()
    except Exception:
        logger.warning("Could not load nse500.csv, using F&O symbols only")
        return []


# =================== SIGNAL EVALUATION ===================
# Signal evaluation logic has been moved to signal_config.py
# which provides a unified evaluate_signal(row, config) function.
# Backward-compatible wrappers (evaluate_fno_signal, evaluate_swing_signal)
# are available via: from signal_config import evaluate_fno_signal, evaluate_swing_signal


# For backward compatibility (used by diag_check.py):
def evaluate_fno_signal(row):
    """F&O signal evaluation — delegates to unified evaluator."""
    return evaluate_signal(row, FNO_CONFIG)


def evaluate_swing_signal(row):
    """Swing signal evaluation — delegates to unified evaluator."""
    return evaluate_signal(row, SWING_CONFIG)


# =================== POSITION SIZING ===================
def calc_position(entry, sl, risk_pct):
    risk_trade = WORKING_CAPITAL * (risk_pct / 100)
    risk_share = abs(entry - sl)
    if risk_share <= 0: return {"risk_per_trade": risk_trade, "suggested_qty": 0}
    qty = max(1, int(risk_trade / risk_share))
    max_pos = WORKING_CAPITAL * 0.20
    if qty * entry > max_pos: qty = max(1, int(max_pos / entry))
    return {"risk_per_trade": round(risk_trade, 2), "suggested_qty": qty}


# =================== DASHBOARD WEBSOCKET BROADCASTER ===================
class SignalBroadcaster:
    def __init__(self):
        self.clients = set()
        self._loop = None
        self.signal_history = []

    def start(self):
        t = threading.Thread(target=self._run, daemon=True)
        t.start()
        logger.info(f"Dashboard WebSocket server starting on ws://{DASHBOARD_WS_HOST}:{DASHBOARD_WS_PORT}")

    def _run(self):
        asyncio.run(self._async_run())

    async def _async_run(self):
        self._loop = asyncio.get_running_loop()
        async with websockets.serve(self._handler, DASHBOARD_WS_HOST, DASHBOARD_WS_PORT):
            await asyncio.Future()  # run forever

    async def _handler(self, ws, path=None):
        self.clients.add(ws)
        try:
            await ws.send(json.dumps({"type": "history", "data": self.signal_history}))
            await ws.send(json.dumps({"type": "status", "data": self._status_data()}))
            async for _ in ws:
                pass
        finally:
            self.clients.discard(ws)

    def _status_data(self):
        return {"state": "running", "fno_signals": sum(1 for s in self.signal_history if s.get("Scanner")=="F&O"),
                "swing_signals": sum(1 for s in self.signal_history if s.get("Scanner")=="Swing"),
                "time": datetime.now().strftime("%H:%M:%S")}

    def broadcast(self, msg_type, data):
        if msg_type == "signal":
            self.signal_history = [s for s in self.signal_history if s.get("Stock") != data.get("Stock")]
            self.signal_history.append(data)
        if self._loop and self.clients:
            asyncio.run_coroutine_threadsafe(self._do_broadcast(msg_type, data), self._loop)

    async def _do_broadcast(self, msg_type, data):
        msg = json.dumps({"type": msg_type, "data": data})
        dead = set()
        for ws in self.clients:
            try: await ws.send(msg)
            except: dead.add(ws)
        self.clients -= dead


# =================== MAIN SCANNER ===================

# Number of worker threads for indicator computation + signal evaluation.
# Keeps the WebSocket thread free to process ticks without blocking.
_NUM_WORKERS = 3

# Maximum rows passed to the indicator engine (reduces computation by ~50%).
_INDICATOR_WINDOW = 200


class LiveScanner:
    def __init__(self, test_mode=False, use_cache=True):
        self.test_mode = test_mode
        self.use_cache = use_cache
        self.kite = None
        self.imap = None
        self.data_mgr = None
        self.broadcaster = SignalBroadcaster()
        self.kws = None
        self.builders = {}
        self.token_to_symbol = {}
        self.symbol_to_token = {}
        self.fno_set = set()
        self.swing_set = set()
        self.signals_today = []
        self._running = False
        # OI tracking
        self.futures_token_to_sym = {}  # futures token -> equity symbol
        self.oi_data = {}               # symbol -> {oi, prev_oi, price, prev_price}
        # Async processing queue: decouples tick ingestion from heavy computation
        self._candle_queue = queue.Queue()
        # Heartbeat tracking
        self._candles_processed = 0

    def authenticate(self):
        logger.info("Step 1/4: Authenticating...")
        self.kite = get_kite()
        if not self.kite: raise RuntimeError("Auth failed. Run kite_auth.py first.")
        logger.info("Authentication successful.")

    def load_instruments(self):
        logger.info("Step 2/4: Loading instruments...")
        self.imap = InstrumentMap(self.kite)
        self.data_mgr = KiteDataManager(self.kite, self.imap)

        fno_syms = FNO_SYMBOLS[:10] if self.test_mode else FNO_SYMBOLS
        nse500_syms = load_nse500_symbols()
        swing_syms = [s for s in nse500_syms if s not in fno_syms][:20] if self.test_mode else nse500_syms

        all_syms = list(set(fno_syms + swing_syms))
        sym_map = self.imap.get_fno_tokens(all_syms)
        self.symbol_to_token = sym_map
        self.token_to_symbol = {v: k for k, v in sym_map.items()}

        self.fno_set = set(fno_syms) & set(sym_map.keys())
        self.swing_set = set(swing_syms) & set(sym_map.keys())

        # Load futures tokens for OI tracking (F&O stocks only)
        fut_map = self.imap.get_futures_tokens(list(self.fno_set))
        self.futures_token_to_sym = {v: k for k, v in fut_map.items()}
        logger.info(f"Mapped {len(fut_map)} futures tokens for OI tracking")

        logger.info(f"Mapped {len(sym_map)} symbols (F&O: {len(self.fno_set)}, Swing: {len(self.swing_set)})")

    def bootstrap_data(self):
        logger.info("Step 3/4: Downloading historical data...")
        all_syms = list(set(list(self.fno_set) + list(self.swing_set)))
        history = self.data_mgr.bulk_download_daily(all_syms, days=400, use_cache=self.use_cache)

        for sym in all_syms:
            df = history.get(sym)
            if df is None or len(df) < 60: continue
            intraday = None
            try: intraday = self.data_mgr.get_intraday_history(sym, "5minute", 1)
            except: pass
            self.builders[sym] = CandleBuilder(sym, df, intraday, CANDLE_INTERVAL_MINUTES, self._on_candle_close)

        logger.info(f"Bootstrapped {len(self.builders)} instruments.")

    def start(self):
        self.broadcaster.start()
        self.broadcaster.broadcast("status", {"state": "bootstrapping", "time": datetime.now().strftime("%H:%M:%S")})
        
        self.authenticate()
        self.load_instruments()
        self.bootstrap_data()
        time.sleep(1)

        logger.info("Step 4/4: Connecting WebSocket...")
        access_token = load_session()
        if not access_token: raise RuntimeError("No access token.")

        self.kws = KiteTicker(KITE_API_KEY, access_token)
        eq_tokens = list(self.token_to_symbol.keys())
        fut_tokens = list(self.futures_token_to_sym.keys())
        all_tokens = eq_tokens + fut_tokens

        def on_ticks(ws, ticks):
            for t in ticks:
                tk = t.get("instrument_token")
                # Equity tick -> candle builder
                sym = self.token_to_symbol.get(tk)
                if sym and sym in self.builders:
                    self.builders[sym].on_tick(
                        t.get("last_price", 0),
                        t.get("volume_traded", 0) or t.get("volume", 0),
                        t.get("exchange_timestamp") or datetime.now())
                # Futures tick -> OI tracking
                fut_sym = self.futures_token_to_sym.get(tk)
                if fut_sym:
                    oi = t.get("oi", 0)
                    ltp = t.get("last_price", 0)
                    if oi and oi > 0:
                        prev = self.oi_data.get(fut_sym, {})
                        self.oi_data[fut_sym] = {
                            "oi": oi,
                            "prev_oi": prev.get("oi", oi),
                            "price": ltp,
                            "prev_price": prev.get("price", ltp),
                        }

        def on_connect(ws, resp):
            logger.info(f"WebSocket connected! Subscribing to {len(eq_tokens)} equity + {len(fut_tokens)} futures tokens...")
            ws.subscribe(all_tokens)
            ws.set_mode(ws.MODE_QUOTE, eq_tokens)
            # Futures need MODE_FULL to get OI data
            if fut_tokens:
                ws.set_mode(ws.MODE_FULL, fut_tokens)
            self.broadcaster.broadcast("status", {"state": "running", "instruments": len(eq_tokens),
                "fno_count": len(self.fno_set), "swing_count": len(self.swing_set),
                "time": datetime.now().strftime("%H:%M:%S")})

        def on_close(ws, code, reason):
            logger.warning(f"WebSocket closed: {code} - {reason}")
        def on_error(ws, code, reason):
            logger.error(f"WebSocket error: {code} - {reason}")

        self.kws.on_ticks = on_ticks
        self.kws.on_connect = on_connect
        self.kws.on_close = on_close
        self.kws.on_error = on_error
        self._running = True

        # Start worker threads that pull from the candle queue
        for i in range(_NUM_WORKERS):
            t = threading.Thread(target=self._worker_loop, name=f"scanner-worker-{i}", daemon=True)
            t.start()
        logger.info(f"Started {_NUM_WORKERS} scanner worker threads")

        threading.Thread(target=self._heartbeat_monitor, daemon=True).start()
        threading.Thread(target=self._close_monitor, daemon=True).start()
        logger.info("LIVE - Streaming market data...")
        self.kws.connect(threaded=False)

    # ── Async processing architecture ──────────────────────────
    #
    # The WebSocket on_ticks callback calls builder.on_tick() which is O(1).
    # When a candle closes, the CandleBuilder callback pushes the symbol
    # onto _candle_queue (instant). Worker threads pull from the queue and
    # do the heavy indicator computation + signal evaluation.
    #
    # This ensures the WebSocket thread is NEVER blocked by computation.

    def _on_candle_close(self, symbol, daily_df, intraday_df):
        """CandleBuilder callback — lightweight push to processing queue."""
        self._candle_queue.put(symbol)

    def _worker_loop(self):
        """Worker thread: pull symbols from the queue and evaluate signals."""
        while self._running:
            try:
                symbol = self._candle_queue.get(timeout=1)
            except queue.Empty:
                continue
            try:
                self._process_candle(symbol)
            except Exception as e:
                logger.error(f"Worker error on {symbol}: {e}", exc_info=True)
            finally:
                self._candle_queue.task_done()

    def _process_candle(self, symbol):
        """Heavy work: compute indicators and evaluate signals for a closed candle."""
        now = datetime.now()
        if now.hour < SCANNER_START_HOUR or (now.hour == SCANNER_START_HOUR and now.minute < SCANNER_START_MINUTE):
            return
        if now.hour > SCANNER_STOP_HOUR or (now.hour == SCANNER_STOP_HOUR and now.minute > SCANNER_STOP_MINUTE):
            return

        self._candles_processed += 1

        builder = self.builders.get(symbol)
        if not builder:
            return
        df = builder.get_merged_daily_df()
        if df is None or len(df) < 60:
            return

        # Truncate to last _INDICATOR_WINDOW rows — sufficient for all lookback
        # periods (EMA50, RSI14, ATR14, BB20, etc.) while cutting compute by ~50%.
        if len(df) > _INDICATOR_WINDOW:
            df = df.iloc[-_INDICATOR_WINDOW:].copy()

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

        # F&O check (with OI confirmation)
        if symbol in self.fno_set:
            result = evaluate_signal(last, FNO_CONFIG)
            if result:
                sig, score = result
                # OI bonus scoring for F&O
                oi_info = self.oi_data.get(symbol, {})
                oi_label = "N/A"
                if oi_info.get("oi") and oi_info.get("prev_oi"):
                    oi_chg = oi_info["oi"] - oi_info["prev_oi"]
                    price_chg = oi_info.get("price", 0) - oi_info.get("prev_price", 0)
                    if oi_chg > 0 and price_chg > 0:
                        oi_label = "Long Buildup"
                        if sig == "BUY": score += 10      # Strong confirmation
                    elif oi_chg > 0 and price_chg < 0:
                        oi_label = "Short Buildup"
                        if sig == "SELL": score += 10     # Strong confirmation
                    elif oi_chg < 0 and price_chg > 0:
                        oi_label = "Short Covering"
                        if sig == "BUY": score += 4       # Weak bullish
                    elif oi_chg < 0 and price_chg < 0:
                        oi_label = "Long Unwinding"
                        if sig == "SELL": score += 4      # Weak bearish

                if score >= FNO_MIN_SCORE:
                    self._emit_signal(symbol, sig, score, last, df, "F&O",
                        FNO_SL_ATR_MULT, FNO_T1_ATR_MULT, FNO_T2_ATR_MULT, FNO_RISK_PCT, FNO_MIN_RR,
                        oi_label=oi_label, oi_data=oi_info)

        # Swing check
        if symbol in self.swing_set:
            result = evaluate_signal(last, SWING_CONFIG)
            if result:
                sig, score = result
                if score >= SWING_MIN_SCORE:
                    self._emit_signal(symbol, sig, score, last, df, "Swing",
                        SWING_SL_ATR_MULT, SWING_T1_ATR_MULT, SWING_T2_ATR_MULT, SWING_RISK_PCT, SWING_MIN_RR)

        # Update LastChecked timestamp for existing signals of this stock
        scan_time = datetime.now().strftime("%H:%M:%S")
        for sig_entry in self.signals_today:
            if sig_entry.get("Stock") == symbol:
                sig_entry["LastChecked"] = scan_time

    def _emit_signal(self, symbol, sig, score, last, df, scanner, sl_mult, t1_mult, t2_mult, risk_pct, min_rr,
                     oi_label="N/A", oi_data=None):
        close = float(last["Close"])
        atr = float(last["ATR"])
        swing_high, swing_low = find_swing_points(df, lookback=10 if scanner=="F&O" else 15)

        if sig == "BUY":
            vwap = float(last.get("VWAP", close))
            entry = round(max(vwap, close * 0.998), 2) if scanner == "F&O" else round(min(close, float(last["EMA9"]) * 1.002), 2)
            if entry > close * 1.005: entry = round(close, 2)
            sl = round(max(swing_low * 0.995, entry - sl_mult * atr), 2)
            t1 = round(entry + t1_mult * atr, 2)
            t2 = round(entry + t2_mult * atr, 2)
        else:
            vwap = float(last.get("VWAP", close))
            entry = round(min(vwap, close * 1.002), 2) if scanner == "F&O" else round(max(close, float(last["EMA9"]) * 0.998), 2)
            if entry < close * 0.995: entry = round(close, 2)
            sl = round(min(swing_high * 1.005, entry + sl_mult * atr), 2)
            t1 = round(entry - t1_mult * atr, 2)
            t2 = round(entry - t2_mult * atr, 2)

        # Enforce max SL% for swing
        if scanner == "Swing":
            sl_pct = abs(entry - sl) / entry * 100
            if sl_pct > SWING_MAX_SL_PCT: return

        risk = abs(entry - sl)
        reward = abs(t1 - entry)
        rr = round(reward / risk, 1) if risk > 0 else 0
        if rr < min_rr: return

        pos = calc_position(entry, sl, risk_pct)

        suggested_opt = "N/A"
        if scanner == "F&O" and self.imap:
            suggested_opt = self.imap.get_suggested_option(symbol, close, sig)

        signal_data = {
            "Stock": symbol, "Signal": sig, "Score": score, "Scanner": scanner,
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
        }

        self.signals_today = [s for s in self.signals_today if s.get("Stock") != symbol]
        self.signals_today.append(signal_data)
        self._save_signals()

        emoji = "\U0001f7e2" if sig == "BUY" else "\U0001f534"
        oi_tag = f" | OI: {oi_label}" if oi_label != "N/A" else ""
        logger.info(f"\n{'='*50}\n  {emoji} [{scanner}] {symbol} - {sig} (Score: {score}){oi_tag}\n"
            f"  Entry: {entry} | SL: {sl} | T1: {t1} | R:R: 1:{rr}\n{'='*50}")

        self.broadcaster.broadcast("signal", signal_data)

    def _save_signals(self):
        if self.signals_today:
            try: pd.DataFrame(self.signals_today).to_csv(SIGNALS_FILE, index=False)
            except: pass

    def _heartbeat_monitor(self):
        """Log scanner health stats every 5 minutes for visibility."""
        while self._running:
            time.sleep(300)  # 5 minutes
            if not self._running:
                break
            total_ticks = sum(b.tick_count for b in self.builders.values())
            now = datetime.now()
            fno_count = sum(1 for s in self.signals_today if s.get("Scanner") == "F&O")
            swing_count = sum(1 for s in self.signals_today if s.get("Scanner") == "Swing")
            logger.info(
                f"\n{'\u2500'*50}\n"
                f"  \U0001f493 HEARTBEAT | {now:%H:%M:%S}\n"
                f"  Ticks received: {total_ticks:,} | Candles processed: {self._candles_processed}\n"
                f"  Active signals: {len(self.signals_today)} "
                f"(F&O: {fno_count}, Swing: {swing_count})\n"
                f"{'\u2500'*50}"
            )
            # Flush latest LastChecked timestamps to CSV
            self._save_signals()
            # Broadcast heartbeat to dashboard
            self.broadcaster.broadcast("heartbeat", {
                "state": "running",
                "total_ticks": total_ticks,
                "candles_processed": self._candles_processed,
                "active_signals": len(self.signals_today),
                "fno_signals": fno_count,
                "swing_signals": swing_count,
                "time": now.strftime("%H:%M:%S"),
            })

    def _close_monitor(self):
        while self._running:
            now = datetime.now()
            if now.hour > MARKET_CLOSE_HOUR or (now.hour == MARKET_CLOSE_HOUR and now.minute >= MARKET_CLOSE_MINUTE + 5):
                logger.info("Market closed. Shutting down...")
                self.shutdown()
                break
            time.sleep(30)

    def shutdown(self):
        self._running = False
        self.broadcaster.broadcast("status", {"state": "stopped", "total_signals": len(self.signals_today)})
        if self.kws:
            try: self.kws.close()
            except: pass
        self._save_signals()
        logger.info(f"Shut down. Signals today: {len(self.signals_today)}")


def main():
    test = "--test" in sys.argv
    no_cache = "--no-cache" in sys.argv

    print()
    print("=" * 60)
    print("  LIVE SCANNER - Zerodha Kite Connect")
    print(f"  Scanners: F&O (10-Factor) + Swing (8-Factor)")
    print(f"  Mode: {'TEST' if test else 'FULL'}")
    print(f"  Dashboard: ws://{DASHBOARD_WS_HOST}:{DASHBOARD_WS_PORT}")
    print(f"  Date: {datetime.now():%d-%b-%Y %H:%M IST}")
    print("=" * 60)

    scanner = LiveScanner(test_mode=test, use_cache=not no_cache)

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
