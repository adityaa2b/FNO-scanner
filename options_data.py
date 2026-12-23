"""
options_data.py — Options Chain Analytics (IV, Greeks, PCR, Max Pain)

Fetches option chain data from Zerodha Kite API, computes Implied Volatility
using Newton-Raphson on Black-Scholes, derives Greeks, and calculates
PCR and Max Pain levels.

Usage:
    from options_data import OptionsDataManager
    mgr = OptionsDataManager(kite, instrument_map, fno_symbols)
    mgr.start_background_refresh()
    data = mgr.get_options_data("RELIANCE")
"""

import os, time, math, threading, logging, json
from datetime import datetime, date, timedelta
import pandas as pd

from live_config import (
    OPTIONS_REFRESH_INTERVAL_SEC, OPTIONS_BATCH_SIZE,
    RISK_FREE_RATE, IV_HISTORY_DIR, DATA_DIR,
)

logger = logging.getLogger(__name__)

def _norm_cdf(x):
    return (1.0 + math.erf(x / math.sqrt(2.0))) / 2.0

def _norm_pdf(x):
    return math.exp(-0.5 * x * x) / math.sqrt(2.0 * math.pi)

def _api_call_with_retry(func, *args, max_retries=4, initial_delay=1.0, **kwargs):
    delay = initial_delay
    for attempt in range(max_retries):
        try:
            return func(*args, **kwargs)
        except Exception as e:
            err_str = str(e).lower()
            if "too many requests" in err_str or "429" in err_str or "limiter" in err_str:
                if attempt < max_retries - 1:
                    logger.warning(f"Rate limit hit in Zerodha API (attempt {attempt+1}/{max_retries}): {e}. Retrying in {delay:.1f}s...")
                    time.sleep(delay)
                    delay *= 2.0
                    continue
            raise e

class OptionsDataManager:
    def __init__(self, kite, instrument_map, fno_symbols):
        """
        Args:
            kite: Authenticated KiteConnect instance
            instrument_map: InstrumentMap instance (has _nfo_df with all NFO instruments)
            fno_symbols: List of F&O symbol strings
        """
        self.kite = kite
        self.imap = instrument_map
        self.fno_symbols = list(fno_symbols)
        self._data = {}  # symbol -> options snapshot dict
        self._data_lock = threading.Lock()
        self._running = False
        self._iv_history = {}  # symbol -> list of daily IV values (for percentile)
        self._initial_pcr = {}
        self._thread = None
        self._load_iv_history()

    def _black_scholes_price(self, S, K, T, r, sigma, opt_type):
        if T <= 0 or sigma <= 0:
            return max(0.0, S - K) if opt_type == 'CE' else max(0.0, K - S)
        
        d1 = (math.log(S / K) + (r + 0.5 * sigma ** 2) * T) / (sigma * math.sqrt(T))
        d2 = d1 - sigma * math.sqrt(T)
        
        if opt_type == 'CE':
            return S * _norm_cdf(d1) - K * math.exp(-r * T) * _norm_cdf(d2)
        else:
            return K * math.exp(-r * T) * _norm_cdf(-d2) - S * _norm_cdf(-d1)

    def _compute_iv(self, option_price, S, K, T, r, opt_type, max_iter=50, tol=1e-5):
        if option_price <= 0 or T <= 0:
            return 0.0
            
        sigma = 0.3
        for _ in range(max_iter):
            price = self._black_scholes_price(S, K, T, r, sigma, opt_type)
            diff = price - option_price
            if abs(diff) < tol:
                break
                
            d1 = (math.log(S / K) + (r + 0.5 * sigma ** 2) * T) / (sigma * math.sqrt(T))
            vega = S * _norm_pdf(d1) * math.sqrt(T)
            
            if vega < 1e-6:
                break
                
            sigma -= diff / vega
            sigma = max(0.01, min(sigma, 5.0))
            
        return sigma

    def _compute_greeks(self, S, K, T, r, sigma, opt_type):
        if T <= 0 or sigma <= 0:
            return {'delta': 0.0, 'gamma': 0.0, 'theta': 0.0, 'vega': 0.0}
            
        d1 = (math.log(S / K) + (r + 0.5 * sigma ** 2) * T) / (sigma * math.sqrt(T))
        d2 = d1 - sigma * math.sqrt(T)
        
        gamma = _norm_pdf(d1) / (S * sigma * math.sqrt(T))
        vega = S * _norm_pdf(d1) * math.sqrt(T) / 100.0
        
        if opt_type == 'CE':
            delta = _norm_cdf(d1)
            theta = (-(S * _norm_pdf(d1) * sigma) / (2 * math.sqrt(T)) - r * K * math.exp(-r * T) * _norm_cdf(d2)) / 365.0
        else:
            delta = _norm_cdf(d1) - 1.0
            theta = (-(S * _norm_pdf(d1) * sigma) / (2 * math.sqrt(T)) + r * K * math.exp(-r * T) * _norm_cdf(-d2)) / 365.0
            
        return {'delta': delta, 'gamma': gamma, 'theta': theta, 'vega': vega}

    def _compute_pcr(self, chain_data):
        calls = chain_data[chain_data['opt_type'] == 'CE']
        puts = chain_data[chain_data['opt_type'] == 'PE']
        total_call_oi = calls['oi'].sum()
        total_put_oi = puts['oi'].sum()
        pcr = total_put_oi / total_call_oi if total_call_oi > 0 else 0.0
        return pcr, total_call_oi, total_put_oi

    def _compute_max_pain(self, chain_data, spot):
        strikes = sorted(chain_data['strike'].unique())
        if not strikes:
            return 0.0
            
        min_loss = float('inf')
        max_pain_strike = strikes[0]
        
        calls = chain_data[chain_data['opt_type'] == 'CE']
        puts = chain_data[chain_data['opt_type'] == 'PE']
        
        for k in strikes:
            c_loss = calls[calls['strike'] <= k]
            call_loss = ((k - c_loss['strike']) * c_loss['oi']).sum()
            
            p_loss = puts[puts['strike'] >= k]
            put_loss = ((p_loss['strike'] - k) * p_loss['oi']).sum()
            
            total_loss = call_loss + put_loss
            if total_loss < min_loss:
                min_loss = total_loss
                max_pain_strike = k
                
        return max_pain_strike

    def _get_all_spot_prices(self):
        spot_map = {}
        keys = [f"NSE:{sym}" for sym in self.fno_symbols]
        for i in range(0, len(keys), 500):
            batch = keys[i:i+500]
            try:
                res = _api_call_with_retry(self.kite.ltp, batch)
                if res:
                    for k, v in res.items():
                        sym = k.split(":")[-1]
                        spot_map[sym] = v.get("last_price", 0.0)
            except Exception as e:
                logger.error(f"Error fetching batch spot prices: {e}")
        return spot_map

    def _get_option_chain(self, symbol, spot=0.0):
        if self.imap._nfo_df is None or self.imap._nfo_df.empty:
            return pd.DataFrame()
            
        df = self.imap._nfo_df
        symbol_opts = df[(df['name'] == symbol) & (df['instrument_type'].isin(['CE', 'PE']))].copy()
        
        if symbol_opts.empty:
            return pd.DataFrame()
            
        symbol_opts['expiry'] = pd.to_datetime(symbol_opts['expiry'])
        today = pd.Timestamp.now().normalize()
        symbol_opts = symbol_opts[symbol_opts['expiry'] >= today]
        
        if symbol_opts.empty:
            return pd.DataFrame()
            
        nearest_expiry = symbol_opts['expiry'].min()
        opts = symbol_opts[symbol_opts['expiry'] == nearest_expiry].copy()
        
        if spot > 0:
            opts = opts[(opts['strike'] >= spot * 0.80) & (opts['strike'] <= spot * 1.20)]
            
        if opts.empty:
            return pd.DataFrame()
        
        tradingsymbols = opts['tradingsymbol'].tolist()
        keys = [f"NFO:{ts}" for ts in tradingsymbols]
        
        quotes = {}
        for i in range(0, len(keys), 500):
            batch = keys[i:i+500]
            try:
                q = _api_call_with_retry(self.kite.quote, batch)
                if q:
                    quotes.update(q)
            except Exception as e:
                logger.error(f"Error fetching quotes for {symbol}: {e}")
                
        records = []
        for _, row in opts.iterrows():
            ts = row['tradingsymbol']
            key = f"NFO:{ts}"
            if key in quotes:
                q = quotes[key]
                records.append({
                    'strike': row['strike'],
                    'opt_type': row['instrument_type'],
                    'ltp': q.get('last_price', 0.0),
                    'oi': q.get('oi', 0),
                    'volume': q.get('volume', 0),
                    'instrument_token': row['instrument_token'],
                    'expiry': row['expiry']
                })
                
        return pd.DataFrame(records)

    def _refresh_symbol(self, symbol, spot=None):
        try:
            if spot is None or spot == 0:
                spot_key = f"NSE:{symbol}"
                try:
                    spot_data = _api_call_with_retry(self.kite.ltp, spot_key)
                    if spot_key not in spot_data:
                        return
                    spot = spot_data[spot_key].get('last_price', 0.0)
                except Exception as e:
                    logger.error(f"Error fetching spot for {symbol}: {e}")
                    return
                
            if spot == 0:
                return
                
            chain = self._get_option_chain(symbol, spot)
            if chain.empty:
                return
                
            expiry = pd.to_datetime(chain['expiry'].iloc[0])
            today = pd.Timestamp.now().normalize()
            days_to_expiry = (expiry - today).days
            T = max(1, days_to_expiry) / 365.0
            
            chain['diff'] = abs(chain['strike'] - spot)
            atm_strike = chain.loc[chain['diff'].idxmin()]['strike']
            
            atm_opts = chain[chain['strike'] == atm_strike]
            ivs = []
            for _, row in atm_opts.iterrows():
                iv = self._compute_iv(row['ltp'], spot, atm_strike, T, RISK_FREE_RATE, row['opt_type'])
                if iv > 0:
                    ivs.append(iv)
            atm_iv = sum(ivs) / len(ivs) if ivs else 0.0
            
            if atm_iv > 0:
                today_str = date.today().isoformat()
                if symbol not in self._iv_history:
                    self._iv_history[symbol] = {}
                self._iv_history[symbol][today_str] = atm_iv
                self._save_iv_history(symbol)
                
            iv_percentile = self._compute_iv_percentile(symbol, atm_iv)
            
            suggested = self.imap.get_suggested_option(symbol, spot, "BUY")
            if suggested != "N/A":
                parts = suggested.split()
                itm_strike = float(parts[0])
                opt_type = parts[1]
                greeks = self._compute_greeks(spot, itm_strike, T, RISK_FREE_RATE, atm_iv, opt_type)
            else:
                greeks = {'delta': 0.0, 'gamma': 0.0, 'theta': 0.0, 'vega': 0.0}
                
            pcr, total_call_oi, total_put_oi = self._compute_pcr(chain)
            
            if symbol not in self._initial_pcr:
                self._initial_pcr[symbol] = pcr
            pcr_change = pcr - self._initial_pcr[symbol]
            
            max_pain = self._compute_max_pain(chain, spot)
            
            calls = chain[chain['opt_type'] == 'CE']
            puts = chain[chain['opt_type'] == 'PE']
            
            call_oi_wall = calls.loc[calls['oi'].idxmax()]['strike'] if not calls.empty else 0.0
            put_oi_wall = puts.loc[puts['oi'].idxmax()]['strike'] if not puts.empty else 0.0
            
            with self._data_lock:
                self._data[symbol] = {
                    'iv': atm_iv,
                    'iv_percentile': iv_percentile,
                    'pcr': pcr,
                    'pcr_change': pcr_change,
                    'max_pain': max_pain,
                    'call_oi_wall': float(call_oi_wall),
                    'put_oi_wall': float(put_oi_wall),
                    'total_call_oi': int(total_call_oi),
                    'total_put_oi': int(total_put_oi),
                    'greeks': greeks,
                    'last_updated': datetime.now().isoformat()
                }
                
        except Exception as e:
            logger.error(f"Error refreshing options for {symbol}: {e}")

    def start_background_refresh(self):
        self._running = True
        self._thread = threading.Thread(target=self._refresh_loop, daemon=True)
        self._thread.start()
        
    def _refresh_loop(self):
        while self._running:
            spot_prices = self._get_all_spot_prices()
            for sym in self.fno_symbols:
                if not self._running:
                    break
                spot = spot_prices.get(sym, 0.0)
                if spot > 0:
                    self._refresh_symbol(sym, spot)
                time.sleep(0.15)
                
            time.sleep(OPTIONS_REFRESH_INTERVAL_SEC)
            
    def get_options_data(self, symbol):
        with self._data_lock:
            return self._data.get(symbol, {})
            
    def _load_iv_history(self):
        os.makedirs(IV_HISTORY_DIR, exist_ok=True)
        for sym in self.fno_symbols:
            path = os.path.join(IV_HISTORY_DIR, f"{sym}.json")
            if os.path.exists(path):
                try:
                    with open(path, 'r') as f:
                        self._iv_history[sym] = json.load(f)
                except:
                    self._iv_history[sym] = {}
            else:
                self._iv_history[sym] = {}

    def _save_iv_history(self, symbol=None):
        os.makedirs(IV_HISTORY_DIR, exist_ok=True)
        symbols_to_save = [symbol] if symbol and symbol in self._iv_history else list(self._iv_history.keys())
        for sym in symbols_to_save:
            data = self._iv_history.get(sym, {})
            path = os.path.join(IV_HISTORY_DIR, f"{sym}.json")
            try:
                with open(path, 'w') as f:
                    json.dump(data, f)
            except Exception as e:
                logger.error(f"Failed to save IV history for {sym}: {e}")
                
    def _compute_iv_percentile(self, symbol, current_iv):
        history = self._iv_history.get(symbol, {})
        if not history:
            return 50.0
            
        sorted_dates = sorted(history.keys())[-30:]
        vals = [history[d] for d in sorted_dates]
        if not vals:
            return 50.0
            
        vals.append(current_iv)
        vals.sort()
        idx = vals.index(current_iv)
        return (idx / (len(vals) - 1)) * 100.0 if len(vals) > 1 else 50.0

    def stop(self):
        self._running = False
        if self._thread:
            self._thread.join()
