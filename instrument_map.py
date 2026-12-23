"""
instrument_map.py — NSE Symbol ↔ Zerodha Instrument Token Mapping

Downloads the full Zerodha instrument list daily (cached),
and provides fast lookups between NSE symbols and instrument tokens.

Usage:
    from instrument_map import InstrumentMap
    imap = InstrumentMap(kite)
    token = imap.get_token("RELIANCE")      # → 738561
    symbol = imap.get_symbol(738561)         # → "RELIANCE"
    fno_tokens = imap.get_fno_tokens(FNO_SYMBOLS)  # → [738561, ...]
"""

import os
import time
import logging
import pandas as pd
from datetime import date

from live_config import INSTRUMENTS_DIR

logger = logging.getLogger(__name__)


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

class InstrumentMap:
    """Manages the mapping between NSE symbols and Zerodha instrument tokens."""

    def __init__(self, kite):
        """
        Initialize the instrument map.

        Args:
            kite: Authenticated KiteConnect instance.
        """
        self.kite = kite
        self._df = None
        self._nfo_df = None
        self._symbol_to_token = {}
        self._token_to_symbol = {}
        self._futures_token_map = {}   # symbol -> futures instrument_token
        self._futures_token_to_sym = {}  # futures token -> equity symbol
        self._load_instruments()

    def _cache_file(self) -> str:
        """Path to today's cached instrument file."""
        today = date.today().strftime("%Y-%m-%d")
        return os.path.join(INSTRUMENTS_DIR, f"instruments_{today}.csv")

    def _nfo_cache_file(self) -> str:
        """Path to today's cached NFO instrument file."""
        today = date.today().strftime("%Y-%m-%d")
        return os.path.join(INSTRUMENTS_DIR, f"nfo_instruments_{today}.csv")

    def _load_instruments(self):
        """Load instruments from cache or download fresh."""
        cache_file = self._cache_file()
        nfo_cache = self._nfo_cache_file()

        # Try loading from cache
        if os.path.exists(cache_file):
            try:
                self._df = pd.read_csv(cache_file)
                self._build_maps()
                logger.info(f"Loaded {len(self._df)} instruments from cache.")
            except Exception as e:
                logger.warning(f"Cache load failed: {e}")
                self._download_instruments(cache_file)
        else:
            self._download_instruments(cache_file)

        # Load NFO instruments for OI tracking
        if os.path.exists(nfo_cache):
            try:
                self._nfo_df = pd.read_csv(nfo_cache)
                self._build_futures_map()
            except Exception:
                self._download_nfo_instruments(nfo_cache)
        else:
            self._download_nfo_instruments(nfo_cache)

    def _download_instruments(self, cache_file: str):
        """Download full instrument list from Zerodha and cache it."""
        print("📥 Downloading instrument list from Zerodha...")

        try:
            instruments = _api_call_with_retry(self.kite.instruments, "NSE")
            self._df = pd.DataFrame(instruments)

            # Save to cache
            self._df.to_csv(cache_file, index=False)
            self._build_maps()
            print(f"   ✅ Loaded {len(self._df)} NSE instruments.")

            # Clean up old cache files (keep only today's)
            self._cleanup_old_cache()

        except Exception as e:
            logger.error(f"Failed to download instruments: {e}")
            raise

    def _download_nfo_instruments(self, cache_file: str):
        """Download NFO (F&O) instrument list for futures OI tracking."""
        try:
            instruments = _api_call_with_retry(self.kite.instruments, "NFO")
            self._nfo_df = pd.DataFrame(instruments)
            self._nfo_df.to_csv(cache_file, index=False)
            self._build_futures_map()
            logger.info(f"Loaded {len(self._nfo_df)} NFO instruments.")
        except Exception as e:
            logger.warning(f"Failed to download NFO instruments: {e}")
            self._nfo_df = pd.DataFrame()

    def _build_maps(self):
        """Build bidirectional symbol ↔ token lookup maps."""
        if self._df is None or self._df.empty:
            return

        # Filter for equity segment (EQ series)
        eq_df = self._df[
            (self._df["segment"] == "NSE") &
            (self._df["instrument_type"] == "EQ")
        ].copy()

        self._symbol_to_token = dict(
            zip(eq_df["tradingsymbol"], eq_df["instrument_token"])
        )
        self._token_to_symbol = dict(
            zip(eq_df["instrument_token"], eq_df["tradingsymbol"])
        )

        # Map indices (e.g. NIFTY 50, NIFTY BANK)
        self._index_to_token = {}
        idx_df = self._df[self._df["segment"] == "INDICES"].copy()
        if not idx_df.empty:
            for _, row in idx_df.iterrows():
                name = str(row.get("tradingsymbol", "")).upper()
                token = int(row.get("instrument_token", 0))
                if name and token:
                    self._index_to_token[name] = token
                    self._token_to_symbol[token] = name

        # Hardcoded fallback for Nifty 50 if missing in cache
        if "NIFTY 50" not in self._index_to_token:
            self._index_to_token["NIFTY 50"] = 256265
            self._token_to_symbol[256265] = "NIFTY 50"

        logger.info(f"Built maps for {len(self._symbol_to_token)} equity + {len(self._index_to_token)} index instruments.")

    def _build_futures_map(self):
        """Build map of equity symbol -> current month futures token."""
        if self._nfo_df is None or self._nfo_df.empty:
            return

        # Filter for stock futures (FUT segment), current month
        fut_df = self._nfo_df[
            (self._nfo_df["instrument_type"] == "FUT") &
            (self._nfo_df["segment"] == "NFO-FUT")
        ].copy()

        if fut_df.empty:
            return

        # Convert expiry to datetime for sorting
        fut_df["expiry"] = pd.to_datetime(fut_df["expiry"])
        today = pd.Timestamp.now().normalize()

        # Keep only non-expired futures
        fut_df = fut_df[fut_df["expiry"] >= today]

        # For each underlying name, pick the nearest expiry (current month)
        for name, group in fut_df.groupby("name"):
            nearest = group.sort_values("expiry").iloc[0]
            token = int(nearest["instrument_token"])
            sym = str(name)
            self._futures_token_map[sym] = token
            self._futures_token_to_sym[token] = sym

        logger.info(f"Built futures map for {len(self._futures_token_map)} F&O stocks.")

    def _cleanup_old_cache(self):
        """Remove instrument cache files older than today."""
        today_str = date.today().strftime("%Y-%m-%d")
        try:
            for fname in os.listdir(INSTRUMENTS_DIR):
                if fname.endswith(".csv") and today_str not in fname:
                    os.remove(os.path.join(INSTRUMENTS_DIR, fname))
        except Exception:
            pass

    # =================== PUBLIC API ===================

    def get_token(self, symbol: str) -> int | None:
        """
        Get the Zerodha instrument token for an NSE symbol.

        Args:
            symbol: NSE trading symbol (e.g., "RELIANCE", "SBIN")

        Returns:
            Instrument token (int) or None if not found.
        """
        token = self._symbol_to_token.get(symbol.upper())
        if token is None:
            # Try with common variations
            for suffix in ["", "LTD", "IND"]:
                alt = f"{symbol.upper()}{suffix}"
                token = self._symbol_to_token.get(alt)
                if token:
                    break
        return int(token) if token is not None else None

    def get_symbol(self, token: int) -> str | None:
        """
        Get the NSE symbol for a Zerodha instrument token.

        Args:
            token: Zerodha instrument token (e.g., 738561)

        Returns:
            Trading symbol (str) or None if not found.
        """
        return self._token_to_symbol.get(token)

    def get_index_token(self, index_name: str = "NIFTY 50") -> int:
        """Get instrument token for an index (default: NIFTY 50)."""
        idx_key = index_name.upper()
        if hasattr(self, "_index_to_token") and idx_key in self._index_to_token:
            return self._index_to_token[idx_key]
        return 256265  # Zerodha standard token for NSE:NIFTY 50

    def get_fno_tokens(self, fno_symbols: list[str]) -> dict[str, int]:
        """
        Map a list of F&O symbols to their instrument tokens.

        Args:
            fno_symbols: List of NSE F&O symbols.

        Returns:
            Dict of {symbol: token} for symbols that were found.
            Symbols not found are logged and skipped.
        """
        result = {}
        missing = []

        for sym in fno_symbols:
            token = self.get_token(sym)
            if token is not None:
                result[sym] = token
            else:
                missing.append(sym)

        if missing:
            logger.warning(f"Could not find tokens for {len(missing)} symbols: {missing[:10]}...")
            print(f"   ⚠️  {len(missing)} symbols not found in instrument list: {', '.join(missing[:5])}...")

        return result

    def get_all_tokens(self) -> dict[str, int]:
        """Return the full symbol → token map."""
        return dict(self._symbol_to_token)

    def get_token_list(self, symbols: list[str]) -> list[int]:
        """Get a flat list of instrument tokens for the given symbols (skipping missing)."""
        tokens = []
        for sym in symbols:
            token = self.get_token(sym)
            if token is not None:
                tokens.append(token)
        return tokens

    def get_futures_token(self, symbol: str) -> int | None:
        """Get the current-month futures instrument token for a symbol."""
        return self._futures_token_map.get(symbol.upper())

    def get_futures_symbol(self, token: int) -> str | None:
        """Get the equity symbol for a futures instrument token."""
        return self._futures_token_to_sym.get(token)

    def get_futures_tokens(self, symbols: list[str]) -> dict[str, int]:
        """Map a list of symbols to their current-month futures tokens."""
        result = {}
        for sym in symbols:
            token = self.get_futures_token(sym)
            if token is not None:
                result[sym] = token
        return result

    def get_suggested_option(self, symbol: str, cmp: float, signal: str) -> str:
        """
        Suggests a current month ITM option strike to avoid theta decay.
        signal: 'BUY' -> CE, 'SELL' -> PE
        """
        if self._nfo_df is None or self._nfo_df.empty:
            return "N/A"

        opt_type = "CE" if signal == "BUY" else "PE"
        
        # Filter for options of the symbol
        df = self._nfo_df[
            (self._nfo_df["name"] == symbol.upper()) &
            (self._nfo_df["instrument_type"] == opt_type)
        ].copy()

        if df.empty:
            return "N/A"

        # Filter current month expiry
        df["expiry"] = pd.to_datetime(df["expiry"])
        today = pd.Timestamp.now().normalize()
        df = df[df["expiry"] >= today]
        if df.empty:
            return "N/A"
            
        # Get nearest expiry
        nearest_expiry = df["expiry"].min()
        df = df[df["expiry"] == nearest_expiry]
        
        # Sort by strike
        df = df.sort_values("strike")
        
        # Find ITM strike.
        # For CE (BUY): ITM means strike <= CMP. We want the highest strike that is <= CMP.
        # For PE (SELL): ITM means strike >= CMP. We want the lowest strike that is >= CMP.
        if opt_type == "CE":
            itm_options = df[df["strike"] <= cmp]
            if not itm_options.empty:
                best_opt = itm_options.iloc[-1]
            else:
                best_opt = df.iloc[0]
        else:
            itm_options = df[df["strike"] >= cmp]
            if not itm_options.empty:
                best_opt = itm_options.iloc[0]
            else:
                best_opt = df.iloc[-1]
                
        strike = best_opt["strike"]
        # Format strike (e.g. 1050.0 -> 1050)
        return f"{int(strike) if strike.is_integer() else strike} {opt_type}"

