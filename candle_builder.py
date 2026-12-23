"""
candle_builder.py — Real-Time OHLCV Candle Builder from WebSocket Ticks

Converts raw tick data from Zerodha's KiteTicker WebSocket into
structured OHLCV candles at configurable intervals (default: 5 minutes).

Each instrument gets its own CandleBuilder instance that:
  1. Pre-loads historical candles on startup (from kite_data.py)
  2. Accumulates live ticks into the "current" forming candle
  3. When the interval boundary is crossed, "closes" the candle
     and appends it to the history DataFrame
  4. Triggers a callback so the scanner can re-evaluate indicators

Usage:
    builder = CandleBuilder(
        symbol="RELIANCE",
        historical_df=daily_df,        # 400 days of daily history
        intraday_df=today_5m_df,       # Today's 5m candles so far
        interval_minutes=5,
        on_candle_close=my_callback,
    )
    # Called on each tick from WebSocket:
    builder.on_tick(ltp=2845.50, volume=123456, timestamp=datetime.now())
"""

import logging
import threading
from datetime import datetime, timedelta
import pandas as pd
import numpy as np

logger = logging.getLogger(__name__)


class CandleBuilder:
    """
    Builds real-time OHLCV candles from tick data for a single instrument.

    Maintains two DataFrames:
      - daily_df: Long-term daily history (for EMA200, RSI, etc.)
      - intraday_df: Today's intraday candles (for VWAP, intraday signals)

    The "current" candle accumulates ticks until the interval boundary,
    then gets appended to intraday_df.
    """

    def __init__(
        self,
        symbol: str,
        daily_df: pd.DataFrame,
        intraday_df: pd.DataFrame = None,
        interval_minutes: int = 5,
        on_candle_close=None,
    ):
        """
        Args:
            symbol: NSE trading symbol (e.g., "RELIANCE")
            daily_df: Historical daily OHLCV DataFrame (400+ days)
            intraday_df: Today's existing intraday candles (from historical API)
            interval_minutes: Candle interval in minutes (default: 5)
            on_candle_close: Callback function(symbol, daily_df, intraday_df)
                             called when a candle closes
        """
        self.symbol = symbol
        self.interval = interval_minutes
        self.on_candle_close = on_candle_close

        # Store the daily history (immutable during the session)
        self.daily_df = daily_df.copy() if daily_df is not None else pd.DataFrame()

        # Today's intraday candles (grows as new candles close)
        if intraday_df is not None and not intraday_df.empty:
            self.intraday_df = intraday_df.copy()
        else:
            self.intraday_df = pd.DataFrame(
                columns=["Open", "High", "Low", "Close", "Volume"]
            )

        # Current forming candle state
        self._current_candle = None
        self._candle_start_time = None
        self._candle_end_time = None
        self._tick_count = 0

        # Track the last close price for the "merged" view
        self._last_close = None
        if not self.daily_df.empty:
            self._last_close = float(self.daily_df["Close"].iloc[-1])

        # Thread safety lock for concurrent access from WebSocket + worker threads
        self._lock = threading.Lock()

        # Pre-allocated merged DataFrame (daily history + today's row)
        self._merged_df = None
        self._today_row_idx = None

    def _get_candle_boundary(self, timestamp: datetime) -> tuple[datetime, datetime]:
        """
        Calculate the start and end times for the candle containing this timestamp.

        For 5-minute candles:
          - 09:15:00 → 09:15:00 to 09:20:00
          - 09:17:32 → 09:15:00 to 09:20:00
          - 09:20:00 → 09:20:00 to 09:25:00
        """
        # Floor to the nearest interval boundary
        minutes_since_midnight = timestamp.hour * 60 + timestamp.minute
        interval_start_minutes = (minutes_since_midnight // self.interval) * self.interval

        start = timestamp.replace(
            hour=interval_start_minutes // 60,
            minute=interval_start_minutes % 60,
            second=0,
            microsecond=0,
        )
        end = start + timedelta(minutes=self.interval)

        return start, end

    def on_tick(self, ltp: float, volume: int = 0, timestamp: datetime = None):
        """
        Process a new tick for this instrument.

        Args:
            ltp: Last Traded Price
            volume: Current total traded volume (cumulative for the day)
            timestamp: Tick timestamp (defaults to now)
        """
        if timestamp is None:
            timestamp = datetime.now()

        self._tick_count += 1
        candle_start, candle_end = self._get_candle_boundary(timestamp)

        # Case 1: First tick ever — initialize the current candle
        if self._current_candle is None:
            self._start_new_candle(ltp, volume, candle_start, candle_end)
            return

        # Case 2: Tick belongs to the same candle — update OHLC
        if candle_start == self._candle_start_time:
            self._update_candle(ltp, volume)
            return

        # Case 3: Tick belongs to a NEW candle — close the old one first
        self._close_candle()
        self._start_new_candle(ltp, volume, candle_start, candle_end)

    def _start_new_candle(self, ltp: float, volume: int, start: datetime, end: datetime):
        """Initialize a new forming candle."""
        self._candle_start_time = start
        self._candle_end_time = end
        self._current_candle = {
            "Open": ltp,
            "High": ltp,
            "Low": ltp,
            "Close": ltp,
            "Volume": 0,  # Will be calculated as delta when candle closes
        }
        self._candle_start_volume = volume
        self._last_close = ltp

    def _update_candle(self, ltp: float, volume: int):
        """Update the current forming candle with a new tick."""
        c = self._current_candle
        c["High"] = max(c["High"], ltp)
        c["Low"] = min(c["Low"], ltp)
        c["Close"] = ltp
        self._last_close = ltp

        # Volume = total volume now - volume at candle start
        if volume > 0 and self._candle_start_volume > 0:
            c["Volume"] = max(0, volume - self._candle_start_volume)

    def _close_candle(self):
        """
        Close the current candle, append it to intraday_df,
        and trigger the on_candle_close callback.
        """
        if self._current_candle is None:
            return

        # Create a DataFrame row for the completed candle
        candle_data = pd.DataFrame(
            [self._current_candle],
            index=pd.DatetimeIndex([self._candle_start_time], name="Date"),
        )

        # Append to intraday history (thread-safe)
        with self._lock:
            if self.intraday_df.empty:
                self.intraday_df = candle_data
            else:
                self.intraday_df = pd.concat([self.intraday_df, candle_data])

        logger.debug(
            f"{self.symbol} candle closed: {self._candle_start_time.strftime('%H:%M')} "
            f"O={self._current_candle['Open']:.2f} H={self._current_candle['High']:.2f} "
            f"L={self._current_candle['Low']:.2f} C={self._current_candle['Close']:.2f} "
            f"V={self._current_candle['Volume']}"
        )

        # Trigger callback for scanner re-evaluation
        if self.on_candle_close:
            try:
                self.on_candle_close(self.symbol, self.daily_df, self.intraday_df)
            except Exception as e:
                logger.error(f"Candle close callback error for {self.symbol}: {e}")

        self._current_candle = None

    # =================== PUBLIC API ===================

    def get_current_price(self) -> float | None:
        """Get the latest price (from current forming candle or last close)."""
        if self._current_candle is not None:
            return self._current_candle["Close"]
        return self._last_close

    def get_merged_daily_df(self) -> pd.DataFrame:
        """
        Get a merged DataFrame: daily history + today's data as the last row.

        Uses a pre-allocated DataFrame with in-place last-row updates
        to avoid expensive pd.concat on every call.

        Returns:
            DataFrame suitable for passing to indicators.add_all_indicators()
        """
        if self.daily_df.empty:
            return self.daily_df

        with self._lock:
            # Lazy-initialize the pre-allocated merged DataFrame
            if self._merged_df is None:
                self._init_merged_df()

            if self._merged_df is None or self._merged_df.empty:
                return self.daily_df

            # Update today's row in-place with latest intraday data
            today_idx = self._merged_df.index[-1]

            if not self.intraday_df.empty:
                self._merged_df.loc[today_idx, "Open"] = float(self.intraday_df["Open"].iloc[0])
                self._merged_df.loc[today_idx, "High"] = float(self.intraday_df["High"].max())
                self._merged_df.loc[today_idx, "Low"] = float(self.intraday_df["Low"].min())
                self._merged_df.loc[today_idx, "Close"] = float(self.intraday_df["Close"].iloc[-1])
                self._merged_df.loc[today_idx, "Volume"] = int(self.intraday_df["Volume"].sum())
            elif self._current_candle is not None:
                self._merged_df.loc[today_idx, "Open"] = self._current_candle["Open"]
                self._merged_df.loc[today_idx, "High"] = self._current_candle["High"]
                self._merged_df.loc[today_idx, "Low"] = self._current_candle["Low"]
                self._merged_df.loc[today_idx, "Close"] = self._current_candle["Close"]
                self._merged_df.loc[today_idx, "Volume"] = self._current_candle["Volume"]

            # Return a copy so callers (indicator engine) don't mutate our cached DataFrame
            return self._merged_df.copy()

    def _init_merged_df(self):
        """
        Pre-allocate the merged DataFrame with a placeholder row for today.
        Called once lazily on first access.
        """
        today_date = datetime.now().date()
        today_ts = datetime.now().replace(hour=0, minute=0, second=0, microsecond=0)
        today_idx = pd.DatetimeIndex([today_ts], name="Date")

        if not self.daily_df.empty and self.daily_df.index[-1].date() == today_date:
            # Today's row already exists in daily history — use it directly
            self._merged_df = self.daily_df.copy()
        else:
            # Append a placeholder row for today
            placeholder = pd.DataFrame(
                [{"Open": 0.0, "High": 0.0, "Low": 0.0, "Close": 0.0, "Volume": 0}],
                index=today_idx,
            )
            self._merged_df = pd.concat([self.daily_df, placeholder])

    def get_intraday_df(self) -> pd.DataFrame:
        """Get today's intraday candle DataFrame."""
        return self.intraday_df

    @property
    def tick_count(self) -> int:
        """Total number of ticks processed."""
        return self._tick_count
