"""
scanner_common.py — Shared Infrastructure for FNO & Swing Scanners

Contains:
  - SignalBroadcaster: WebSocket server for React dashboard
  - calc_position: Position sizing calculator
  - BaseScanner: Abstract base class with shared lifecycle
    (auth, instruments, bootstrap, WebSocket, candle queue, workers)

Usage:
    Subclassed by fno_scanner.py and swing_scanner.py
"""

import os, sys, io, time, json, signal, threading, asyncio, logging, queue
from datetime import datetime, date, timedelta
from abc import ABC, abstractmethod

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
    SCANNER_START_HOUR, SCANNER_START_MINUTE,
    SCANNER_STOP_HOUR, SCANNER_STOP_MINUTE,
    MARKET_CLOSE_HOUR, MARKET_CLOSE_MINUTE,
    KITE_API_KEY, OUTPUT_DIR, LOG_DIR,
    DASHBOARD_WS_HOST, DASHBOARD_WS_PORT,
    NIFTY_INDEX_SYMBOL,
)
from kite_auth import get_kite, load_session
from instrument_map import InstrumentMap
from kite_data import KiteDataManager
from candle_builder import CandleBuilder

logger = logging.getLogger("scanner_common")

_NUM_WORKERS = 3
_INDICATOR_WINDOW = 200


def load_nse500_symbols():
    """Load NSE 500 symbols from CSV."""
    try:
        df = pd.read_csv(SYMBOL_FILE)
        return df["Symbol"].tolist()
    except Exception:
        logger.warning("Could not load nse500.csv, using F&O symbols only")
        return []


def calc_position(entry, sl, risk_pct):
    risk_trade = WORKING_CAPITAL * (risk_pct / 100)
    risk_share = abs(entry - sl)
    if risk_share <= 0: return {"risk_per_trade": risk_trade, "suggested_qty": 0}
    qty = max(1, int(risk_trade / risk_share))
    max_pos = WORKING_CAPITAL * 0.20
    if qty * entry > max_pos: qty = max(1, int(max_pos / entry))
    return {"risk_per_trade": round(risk_trade, 2), "suggested_qty": qty}


_shared_broadcaster = None
_broadcaster_lock = threading.Lock()


def get_signal_broadcaster():
    """Get or create the shared SignalBroadcaster singleton."""
    global _shared_broadcaster
    with _broadcaster_lock:
        if _shared_broadcaster is None:
            _shared_broadcaster = SignalBroadcaster()
        return _shared_broadcaster


class SignalBroadcaster:
    def __init__(self):
        self.clients = set()
        self._loop = None
        self.signal_history = []
        self._started = False
        self._lock = threading.Lock()

    def start(self):
        with self._lock:
            if self._started:
                return
            self._started = True
            t = threading.Thread(target=self._run, daemon=True, name="SignalBroadcaster")
            t.start()
            logger.info(f"Dashboard WebSocket server starting on ws://{DASHBOARD_WS_HOST}:{DASHBOARD_WS_PORT}")

    def _run(self):
        asyncio.run(self._async_run())

    async def _async_run(self):
        self._loop = asyncio.get_running_loop()
        try:
            async with websockets.serve(self._handler, DASHBOARD_WS_HOST, DASHBOARD_WS_PORT):
                await asyncio.Future()  # run forever
        except OSError as e:
            logger.warning(f"Dashboard WebSocket server port {DASHBOARD_WS_PORT} notice: {e}")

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
        return {"state": "running", "fno_signals": sum(1 for s in self.signal_history if s.get("Scanner") in ("F&O", "FNO")),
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


class BaseScanner(ABC):
    """Abstract base scanner providing shared lifecycle management."""
    
    def __init__(self, scanner_name, test_mode=False, use_cache=True):
        self.scanner_name = scanner_name
        self.test_mode = test_mode
        self.use_cache = use_cache
        self.kite = None
        self.imap = None
        self.data_mgr = None
        self.broadcaster = get_signal_broadcaster()
        self.kws = None
        self.builders = {}
        self.token_to_symbol = {}
        self.symbol_to_token = {}
        self.symbols = set()  # Active symbols for this scanner
        self.signals_today = []
        self._running = False
        self.futures_token_to_sym = {}
        self.oi_data = {}  # symbol -> {oi, prev_oi, price, prev_price}
        self._candle_queue = queue.Queue()
        self._candles_processed = 0
        self._signals_file = os.path.join(OUTPUT_DIR, f"{scanner_name}_signals_{date.today():%Y-%m-%d}.csv")
    
    def authenticate(self):
        """Step 1: Authenticate with Zerodha."""
        # Same as live_scanner.py authenticate()
        logger.info("Step 1/4: Authenticating...")
        self.kite = get_kite()
        if not self.kite:
            raise RuntimeError("Auth failed. Run kite_auth.py first.")
        logger.info("Authentication successful.")
    
    def load_instruments(self):
        """Step 2: Load instruments — creates InstrumentMap and KiteDataManager.
        Subclasses should call super().load_instruments() first, then set up
        their own symbol sets and token mappings."""
        logger.info("Step 2/4: Loading instruments...")
        self.imap = InstrumentMap(self.kite)
        self.data_mgr = KiteDataManager(self.kite, self.imap)
    
    def bootstrap_data(self):
        """Step 3: Download historical data and create candle builders."""
        logger.info("Step 3/4: Downloading historical data...")
        all_syms = list(set(self.token_to_symbol.values()))
        history = self.data_mgr.bulk_download_daily(all_syms, days=400, use_cache=self.use_cache)
        
        for sym in all_syms:
            df = history.get(sym)
            if df is None or len(df) < 60:
                continue
            intraday = None
            try:
                intraday = self.data_mgr.get_intraday_history(sym, "5minute", 1)
            except:
                pass
            self.builders[sym] = CandleBuilder(
                sym, df, intraday, CANDLE_INTERVAL_MINUTES, self._on_candle_close
            )
        logger.info(f"Bootstrapped {len(self.builders)} instruments.")
    
    def _pre_connect_hook(self):
        """Hook for subclasses to start background services before WebSocket connect.
        Override in subclasses (e.g., to start options data refresh)."""
        pass
    
    def start(self):
        """Start the scanner lifecycle."""
        self.broadcaster.start()
        self.broadcaster.broadcast("status", {
            "state": "bootstrapping",
            "scanner": self.scanner_name,
            "time": datetime.now().strftime("%H:%M:%S")
        })
        
        self.authenticate()
        self.load_instruments()
        self.bootstrap_data()
        time.sleep(1)
        
        # Hook for subclasses to start background services before blocking connect
        self._pre_connect_hook()
        
        logger.info("Step 4/4: Connecting WebSocket...")
        access_token = load_session()
        if not access_token:
            raise RuntimeError("No access token.")
        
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
                        t.get("exchange_timestamp") or datetime.now()
                    )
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
            if fut_tokens:
                ws.set_mode(ws.MODE_FULL, fut_tokens)
            self.broadcaster.broadcast("status", {
                "state": "running",
                "scanner": self.scanner_name,
                "instruments": len(eq_tokens),
                "time": datetime.now().strftime("%H:%M:%S")
            })
        
        def on_close(ws, code, reason):
            logger.warning(f"WebSocket closed: {code} - {reason}")
        def on_error(ws, code, reason):
            logger.error(f"WebSocket error: {code} - {reason}")
        
        self.kws.on_ticks = on_ticks
        self.kws.on_connect = on_connect
        self.kws.on_close = on_close
        self.kws.on_error = on_error
        self._running = True
        
        for i in range(_NUM_WORKERS):
            t = threading.Thread(target=self._worker_loop, name=f"{self.scanner_name}-worker-{i}", daemon=True)
            t.start()
        logger.info(f"Started {_NUM_WORKERS} scanner worker threads")
        
        threading.Thread(target=self._heartbeat_monitor, daemon=True).start()
        threading.Thread(target=self._close_monitor, daemon=True).start()
        logger.info(f"LIVE - {self.scanner_name} streaming market data...")
        self.kws.connect(threaded=True)
        while self._running:
            time.sleep(1)
    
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
    
    @abstractmethod
    def _process_candle(self, symbol):
        """Process a closed candle — implemented by subclasses."""
        pass
    
    def _is_scan_time(self):
        """Check if current time is within the active scan window."""
        now = datetime.now()
        if now.hour < SCANNER_START_HOUR or (now.hour == SCANNER_START_HOUR and now.minute < SCANNER_START_MINUTE):
            return False
        if now.hour > SCANNER_STOP_HOUR or (now.hour == SCANNER_STOP_HOUR and now.minute > SCANNER_STOP_MINUTE):
            return False
        return True
    
    def _save_signals(self):
        if self.signals_today:
            try:
                pd.DataFrame(self.signals_today).to_csv(self._signals_file, index=False)
            except:
                pass
    
    def _heartbeat_monitor(self):
        """Log scanner health stats every 5 minutes."""
        while self._running:
            time.sleep(300)
            if not self._running:
                break
            total_ticks = sum(b.tick_count for b in self.builders.values())
            now = datetime.now()
            logger.info(
                f"\n{'\u2500'*50}\n"
                f"  \U0001f493 HEARTBEAT [{self.scanner_name}] | {now:%H:%M:%S}\n"
                f"  Ticks: {total_ticks:,} | Candles: {self._candles_processed}\n"
                f"  Active signals: {len(self.signals_today)}\n"
                f"{'\u2500'*50}"
            )
            self._save_signals()
            self.broadcaster.broadcast("heartbeat", {
                "state": "running",
                "scanner": self.scanner_name,
                "total_ticks": total_ticks,
                "candles_processed": self._candles_processed,
                "active_signals": len(self.signals_today),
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
    
    def get_nifty_regime(self) -> dict:
        """Calculate real-time Nifty 50 market regime (trend, VWAP, EMA20).
        
        Returns:
            dict with:
                'regime': 'BULLISH' | 'BEARISH' | 'NEUTRAL',
                'close': float,
                'vwap': float,
                'ema20': float,
                'above_vwap': bool,
                'above_ema20': bool
        """
        nifty_builder = self.builders.get(NIFTY_INDEX_SYMBOL)
        if not nifty_builder:
            return {"regime": "NEUTRAL", "close": 0, "vwap": 0, "ema20": 0, "above_vwap": True, "above_ema20": True}
        
        try:
            close = nifty_builder.get_current_price()
            if close is None:
                return {"regime": "NEUTRAL", "close": 0, "vwap": 0, "ema20": 0, "above_vwap": True, "above_ema20": True}
            
            intraday_df = nifty_builder.get_intraday_df()
            vwap = close
            ema20 = close
            if intraday_df is not None and len(intraday_df) >= 5:
                tp = (intraday_df["High"] + intraday_df["Low"] + intraday_df["Close"]) / 3.0
                cum_vol = intraday_df["Volume"].cumsum()
                cum_tp_vol = (tp * intraday_df["Volume"]).cumsum()
                if cum_vol.iloc[-1] > 0:
                    vwap = float(cum_tp_vol.iloc[-1] / cum_vol.iloc[-1])
                ema20 = float(intraday_df["Close"].ewm(span=20, adjust=False).mean().iloc[-1])
            
            above_vwap = close >= vwap
            above_ema20 = close >= ema20
            
            if above_vwap and above_ema20:
                regime = "BULLISH"
            elif not above_vwap and not above_ema20:
                regime = "BEARISH"
            else:
                regime = "NEUTRAL"
                
            return {
                "regime": regime,
                "close": round(close, 2),
                "vwap": round(vwap, 2),
                "ema20": round(ema20, 2),
                "above_vwap": above_vwap,
                "above_ema20": above_ema20,
            }
        except Exception as e:
            logger.debug(f"Error computing Nifty regime: {e}")
            return {"regime": "NEUTRAL", "close": 0, "vwap": 0, "ema20": 0, "above_vwap": True, "above_ema20": True}

    def shutdown(self):
        self._running = False
        self.broadcaster.broadcast("status", {
            "state": "stopped",
            "scanner": self.scanner_name,
            "total_signals": len(self.signals_today)
        })
        if self.kws:
            try:
                self.kws.close()
            except:
                pass
        self._save_signals()
        logger.info(f"{self.scanner_name} shut down. Signals today: {len(self.signals_today)}")

