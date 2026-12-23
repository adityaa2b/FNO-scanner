# Live F&O & Swing Market Scanner

A real-time Indian equity and F&O (Futures & Options) market scanner powered by **Zerodha Kite Connect**, featuring multi-timeframe technical confluence, options chain & OI wall analysis, active signal lifecycle tracking, Telegram alerts, backtesting, and a live web dashboard.

---

## Key Features

- **Dual Scanning Modes** (`fno`, `swing`, or `both` in parallel):
  - **F&O Intraday Scanner (`fno_scanner.py`)**: 10-factor technical confluence + 5-factor options chain analysis with active trade tracking.
  - **Swing 2–3 Day Scanner (`swing_scanner.py`)**: 9-factor technical confluence across the NSE 500 universe (`nse500.csv`).
- **High-Probability Institutional Filters**:
  - Multi-timeframe alignment gate (Daily 200 EMA & 50 EMA Stage 2 trend).
  - Nifty 50 market regime gate (VWAP & EMA20 alignment).
  - Options Open Interest (OI) wall clearance & Put-Call Ratio (PCR) filtering.
  - Prime time-of-day execution windows to avoid opening whipsaws and mid-day chop.
- **Smart Entry & Risk Management**:
  - Pullback entry detection toward EMA9 / VWAP (`pullback_entry.py`).
  - ATR-based Stop Loss, Target 1 / Target 2 scaling, and automated breakeven/trailing SL logic (`active_signal_tracker.py`).
- **Real-Time WebSocket Streaming & Candle Builder**:
  - Live tick ingestion via `KiteTicker` and 5-minute OHLCV candle aggregation (`candle_builder.py`).
- **Live Dashboard & Instant Alerts**:
  - Interactive browser dashboard (`dashboard.html`) fed via local WebSocket/HTTP.
  - Instant Telegram notifications for new signals, target hits, and reversal/exit alerts (`kite_telegram.py`).
- **Backtesting & Parameter Optimization**:
  - Historical strategy validation and parameter tuning (`backtest_fno.py`, `backtest_high_winrate.py`, `optimize_params.py`).

---

## Tech Stack

- **Language:** Python 3.10+
- **Broker & Market Data API:** Zerodha `kiteconnect` (REST + `KiteTicker` WebSocket)
- **Data Processing:** `pandas`, `numpy`
- **Web / Auth Server:** `flask`, `requests`, `python-dotenv`
- **Frontend:** HTML / CSS / JavaScript (`dashboard.html`)
- **Notifications:** Telegram Bot API

---

## Project Structure

```text
├── run_scanner.py            # Unified CLI entry point (fno | swing | both)
├── fno_scanner.py            # F&O intraday scanner
├── swing_scanner.py          # Swing (2-3 day) scanner
├── live_scanner.py           # Live NSE/F&O scanner
├── live_fno_scanner.py       # Live F&O scanner engine
├── scanner_common.py         # Shared scanner base & WebSocket wiring
├── active_signal_tracker.py  # Active trade & trailing SL/target tracking
├── candle_builder.py         # Real-time 5-min OHLCV candle builder
├── indicators.py             # Technical indicator calculations
├── options_data.py           # Options chain, PCR & OI wall analytics
├── pullback_entry.py         # Pullback entry & trend maturity filter
├── instrument_map.py         # NSE/NFO instrument token mapping
├── kite_auth.py              # Zerodha Kite OAuth login & session manager
├── kite_data.py              # Historical & live market data fetcher
├── kite_telegram.py          # Telegram alert dispatcher
├── live_config.py            # Centralized parameters & env configuration
├── signal_config.py          # Signal scoring & rule definitions
├── backtest_fno.py           # F&O strategy backtester
├── backtest_high_winrate.py  # High-winrate setup backtester
├── optimize_params.py        # Parameter optimization script
├── dashboard.html            # Live signal dashboard UI
├── nse500.csv                # NSE 500 symbol universe
├── requirements.txt          # Python dependencies
└── .env.example              # Environment variable template
```

---

## Setup & Installation

1. **Clone the repository**
   ```bash
   git clone https://github.com/<your-username>/<your-repo>.git
   cd <your-repo>
   ```

2. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

3. **Configure environment variables**
   Copy `.env.example` to `.env` and fill in your Zerodha Kite Connect and Telegram credentials:
   ```bash
   cp .env.example .env
   ```

4. **Authenticate with Zerodha Kite**
   ```bash
   python kite_auth.py
   ```

---

## Usage

```bash
# Run the F&O Intraday Scanner (default)
python run_scanner.py

# Run the Swing Scanner
python run_scanner.py --mode swing

# Run both scanners in parallel
python run_scanner.py --mode both

# Run in test mode with a reduced symbol list
python run_scanner.py --test

# Skip local historical data cache
python run_scanner.py --no-cache
```

---

## Disclaimer

This project is built for educational, research, and personal algorithmic trading workflows. Always validate strategies thoroughly before trading live capital.
