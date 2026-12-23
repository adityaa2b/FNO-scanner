"""
kite_data.py — Historical Data Layer via Zerodha Kite Connect REST API

Replaces yfinance with Zerodha's official Historical Data API.
Provides reliable, exchange-grade OHLCV data for indicator calculation.

Features:
  - Downloads daily and intraday (5m, 15m) OHLCV data
  - Handles Zerodha rate limits (3 req/sec) automatically
  - Caches daily data to reduce API calls
  - Returns pandas DataFrames compatible with the indicator engine

Usage:
    from kite_data import KiteDataManager
    data_mgr = KiteDataManager(kite, instrument_map)
    df = data_mgr.get_daily_history("RELIANCE", days=400)
    df_5m = data_mgr.get_intraday_history("RELIANCE", interval="5minute", days=5)
"""

import os
import time
import logging
import threading
import pandas as pd
import numpy as np
from datetime import datetime, date, timedelta

from live_config import DATA_DIR, HISTORY_DAYS

logger = logging.getLogger(__name__)

# Zerodha rate limits: 3 requests per second for historical data
RATE_LIMIT_DELAY = 0.35  # 350ms between requests (stays under 3/sec)

# Process-wide rate limit state for multi-threaded scanner runs
_global_rate_limit_lock = threading.Lock()
_global_last_request_time = 0.0

# Cache directory for daily historical data
HISTORY_CACHE_DIR = os.path.join(DATA_DIR, "history_cache")
os.makedirs(HISTORY_CACHE_DIR, exist_ok=True)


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


class KiteDataManager:
    """Manages historical data downloads via Zerodha Kite Connect."""

    def __init__(self, kite, instrument_map):
        """
        Args:
            kite: Authenticated KiteConnect instance.
            instrument_map: InstrumentMap instance for symbol → token lookup.
        """
        self.kite = kite
        self.imap = instrument_map

    def _rate_limit(self):
        """Enforce rate limiting between API calls across all instances and threads."""
        global _global_last_request_time
        with _global_rate_limit_lock:
            elapsed = time.time() - _global_last_request_time
            if elapsed < RATE_LIMIT_DELAY:
                time.sleep(RATE_LIMIT_DELAY - elapsed)
            _global_last_request_time = time.time()

    def _cache_key(self, symbol: str, interval: str) -> str:
        """Generate a cache file path."""
        today = date.today().strftime("%Y-%m-%d")
        return os.path.join(HISTORY_CACHE_DIR, f"{symbol}_{interval}_{today}.csv")

    def _is_cache_valid(self, cache_file: str) -> bool:
        """Check if a cache file is valid (exists and from today)."""
        if not os.path.exists(cache_file):
            return False
        try:
            mtime = datetime.fromtimestamp(os.path.getmtime(cache_file))
            return mtime.date() == date.today()
        except Exception:
            return False

    # =================== DAILY HISTORY ===================

    def get_daily_history(
        self,
        symbol: str,
        days: int = HISTORY_DAYS,
        use_cache: bool = True,
    ) -> pd.DataFrame | None:
        """
        Download daily OHLCV data for a symbol.

        Args:
            symbol: NSE trading symbol (e.g., "RELIANCE")
            days: Number of calendar days of history
            use_cache: Whether to use local cache

        Returns:
            DataFrame with columns: Open, High, Low, Close, Volume
            Index: DatetimeIndex
        """
        cache_file = self._cache_key(symbol, "day")

        # Check cache
        if use_cache and self._is_cache_valid(cache_file):
            try:
                df = pd.read_csv(cache_file, index_col=0, parse_dates=True)
                if not df.empty and len(df) >= 50:
                    return df
            except Exception:
                pass

        # Resolve instrument token
        token = self.imap.get_token(symbol)
        if token is None:
            logger.warning(f"No instrument token for {symbol}")
            return None

        # Download from Zerodha
        to_date = datetime.now()
        from_date = to_date - timedelta(days=days)

        try:
            self._rate_limit()
            records = _api_call_with_retry(
                self.kite.historical_data,
                instrument_token=token,
                from_date=from_date.strftime("%Y-%m-%d"),
                to_date=to_date.strftime("%Y-%m-%d"),
                interval="day",
            )

            if not records:
                logger.warning(f"No daily data returned for {symbol}")
                return None

            df = pd.DataFrame(records)
            df = self._normalize_dataframe(df)

            if df is not None and not df.empty:
                # Save to cache
                try:
                    df.to_csv(cache_file)
                except Exception:
                    pass

            return df

        except Exception as e:
            logger.error(f"Failed to download daily data for {symbol}: {e}")
            return None

    # =================== INTRADAY HISTORY ===================

    def get_intraday_history(
        self,
        symbol: str,
        interval: str = "5minute",
        days: int = 5,
    ) -> pd.DataFrame | None:
        """
        Download intraday OHLCV data for a symbol.

        Args:
            symbol: NSE trading symbol
            interval: "5minute", "15minute", "30minute", "60minute"
            days: Number of calendar days (max 60 for minute data)

        Returns:
            DataFrame with columns: Open, High, Low, Close, Volume
        """
        token = self.imap.get_token(symbol)
        if token is None:
            logger.warning(f"No instrument token for {symbol}")
            return None

        to_date = datetime.now()
        from_date = to_date - timedelta(days=min(days, 60))

        try:
            self._rate_limit()
            records = _api_call_with_retry(
                self.kite.historical_data,
                instrument_token=token,
                from_date=from_date.strftime("%Y-%m-%d"),
                to_date=to_date.strftime("%Y-%m-%d"),
                interval=interval,
            )

            if not records:
                return None

            df = pd.DataFrame(records)
            return self._normalize_dataframe(df)

        except Exception as e:
            logger.error(f"Failed to download {interval} data for {symbol}: {e}")
            return None

    # =================== BULK DOWNLOAD ===================

    def bulk_download_daily(
        self,
        symbols: list[str],
        days: int = HISTORY_DAYS,
        use_cache: bool = True,
    ) -> dict[str, pd.DataFrame]:
        """
        Download daily history for multiple symbols with progress tracking.

        Args:
            symbols: List of NSE trading symbols
            days: Days of history
            use_cache: Whether to use cache

        Returns:
            Dict of {symbol: DataFrame}
        """
        result = {}
        total = len(symbols)
        cached = 0
        downloaded = 0
        failed = 0

        # Only clear all cache if use_cache is False; otherwise clean up old cache from previous days
        if not use_cache:
            self.clear_all_cache()
        else:
            self.cleanup_old_cache(max_age_days=1)

        print(f"\n>> Fetching daily history for {total} symbols...")

        for i, symbol in enumerate(symbols):
            pct = (i + 1) / total * 100

            # Try cache first
            cache_file = self._cache_key(symbol, "day")
            if use_cache and self._is_cache_valid(cache_file):
                try:
                    df = pd.read_csv(cache_file, index_col=0, parse_dates=True)
                    if not df.empty and len(df) >= 50:
                        result[symbol] = df
                        cached += 1
                        continue
                except Exception:
                    pass

            # Download
            print(f"   [{i+1}/{total}] ({pct:.0f}%) {symbol}...", end="", flush=True)
            df = self.get_daily_history(symbol, days=days, use_cache=False)

            if df is not None and not df.empty:
                result[symbol] = df
                downloaded += 1
                print(f" OK ({len(df)} days)")
            else:
                failed += 1
                print(" SKIP")

        print(f"\n   📊 Summary: {cached} cached, {downloaded} downloaded, {failed} failed")
        return result

    # =================== DATA NORMALIZATION ===================

    def _normalize_dataframe(self, df: pd.DataFrame) -> pd.DataFrame | None:
        """
        Normalize Zerodha's response into a standard OHLCV DataFrame.

        Zerodha returns: date, open, high, low, close, volume
        We need:        Date (index), Open, High, Low, Close, Volume
        """
        if df is None or df.empty:
            return None

        # Rename columns to match our indicator engine
        col_map = {
            "date": "Date",
            "open": "Open",
            "high": "High",
            "low": "Low",
            "close": "Close",
            "volume": "Volume",
        }
        df = df.rename(columns=col_map)

        required = ["Open", "High", "Low", "Close", "Volume"]
        if not all(c in df.columns for c in required):
            logger.warning(f"Missing required columns. Got: {list(df.columns)}")
            return None

        # Set date as index
        if "Date" in df.columns:
            df["Date"] = pd.to_datetime(df["Date"])
            df = df.set_index("Date")
            df = df.sort_index()

        # Ensure numeric types
        for col in required:
            df[col] = pd.to_numeric(df[col], errors="coerce")

        # Drop rows with NaN in essential columns
        df = df.dropna(subset=["Open", "High", "Low", "Close"])

        return df

    # =================== CACHE MANAGEMENT ===================

    def clear_all_cache(self):
        """Delete ALL cached history files."""
        removed = 0
        try:
            for fname in os.listdir(HISTORY_CACHE_DIR):
                fpath = os.path.join(HISTORY_CACHE_DIR, fname)
                if os.path.isfile(fpath) and fname.endswith(".csv"):
                    try:
                        os.remove(fpath)
                        removed += 1
                    except (PermissionError, OSError):
                        pass
            if removed:
                logger.info(f"🗑️  Cleared {removed} cached history files")
        except Exception as e:
            logger.warning(f"Cache cleanup error: {e}")

    def cleanup_old_cache(self, max_age_days: int = 1):
        """Delete cache files from previous days."""
        today = date.today()
        removed = 0
        try:
            for fname in os.listdir(HISTORY_CACHE_DIR):
                fpath = os.path.join(HISTORY_CACHE_DIR, fname)
                if os.path.isfile(fpath) and fname.endswith(".csv"):
                    try:
                        mtime = datetime.fromtimestamp(os.path.getmtime(fpath)).date()
                        if mtime < today:
                            os.remove(fpath)
                            removed += 1
                    except (PermissionError, OSError):
                        pass
            if removed:
                logger.info(f"Cleaned up {removed} stale cache files from previous days")
        except Exception:
            pass
