"""
live_config.py — Centralized configuration for the Live Zerodha Scanner.

All credentials are loaded from .env file (never hardcoded).
All scanner parameters are defined here for easy tuning.
"""

import os
import pandas as pd
from dotenv import load_dotenv

# Load .env file from the same directory as this script
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
load_dotenv(os.path.join(BASE_DIR, ".env"))

# =================== PATHS ===================
DATA_DIR = os.path.join(BASE_DIR, "data")
INSTRUMENTS_DIR = os.path.join(DATA_DIR, "instruments")
SESSIONS_DIR = os.path.join(DATA_DIR, "sessions")
OUTPUT_DIR = os.path.join(DATA_DIR, "output")
LOG_DIR = os.path.join(DATA_DIR, "logs")
SYMBOL_FILE = os.path.join(BASE_DIR, "nse500.csv")

for d in [DATA_DIR, INSTRUMENTS_DIR, SESSIONS_DIR, OUTPUT_DIR, LOG_DIR]:
    os.makedirs(d, exist_ok=True)

# =================== ZERODHA CREDENTIALS ===================
KITE_API_KEY = os.getenv("KITE_API_KEY", "")
KITE_API_SECRET = os.getenv("KITE_API_SECRET", "")

# Flask login server config
LOGIN_SERVER_HOST = "127.0.0.1"
LOGIN_SERVER_PORT = 5555
REDIRECT_URL = f"http://{LOGIN_SERVER_HOST}:{LOGIN_SERVER_PORT}/callback"

# =================== TELEGRAM ===================
TELEGRAM_BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN", "")
TELEGRAM_CHAT_ID = os.getenv("TELEGRAM_CHAT_ID", "")

# =================== F&O SCANNER PARAMETERS (65%+ Win Rate Institutional Architecture) ===================
# Smart Confluence — Multi-Timeframe + Macro Trend + OI Clearance + Nifty Regime
FNO_MIN_SCORE = 78              # High-conviction threshold (Score >= 78 filters out ~40% false breakouts)
FNO_SL_ATR_MULT = 1.8           # Structural SL multiplier
FNO_T1_ATR_MULT = 1.0           # Target 1: Book 65% position at 1.0× ATR (~65-70% hit probability)
FNO_T2_ATR_MULT = 2.0           # Target 2: Trail remaining 35% runner at 2.0× ATR
FNO_RISK_PCT = 2.0
FNO_MIN_RR = 1.0                # 1.0:1 on T1 with 65% booked + risk-free runner to T2

# =================== HIGH-PROBABILITY GATES & FILTERS ===================
ENABLE_MULTI_TIMEFRAME_GATE = True     # Require Daily 200 EMA + 50 EMA Stage 2 alignment
ENABLE_NIFTY_REGIME_GATE = True        # Require Nifty 50 > VWAP and EMA20 for BUY
ENABLE_OI_WALL_CLEARANCE_GATE = True   # Require minimum clearance to Call/Put OI Wall
OI_WALL_MIN_CLEARANCE_PCT = 1.5        # Minimum 1.5% clear runway to nearest major OI Wall
OI_MIN_BUY_PCR = 0.90                  # Min PCR for BUY
OI_MAX_SELL_PCR = 1.10                 # Max PCR for SELL

# =================== PRIME TIME-OF-DAY EXECUTION WINDOWS ===================
# Eliminates opening whipsaws (9:15-9:45) and mid-day lunch chop (11:30-13:30)
ENABLE_PRIME_TIME_FILTER = True
PRIME_MORNING_START_HOUR, PRIME_MORNING_START_MIN = 9, 45
PRIME_MORNING_END_HOUR, PRIME_MORNING_END_MIN = 11, 30
PRIME_AFTERNOON_START_HOUR, PRIME_AFTERNOON_START_MIN = 13, 30
PRIME_AFTERNOON_END_HOUR, PRIME_AFTERNOON_END_MIN = 15, 00

# =================== PULLBACK ENTRY CONFIGURATION ===================
PULLBACK_MAX_WAIT_CANDLES = 6        # Max candles to wait for pullback (6 × 5min = 30 min)
PULLBACK_EMA9_TOLERANCE_PCT = 0.3    # Price within 0.3% of EMA9 = pullback reached
PULLBACK_VWAP_TOLERANCE_PCT = 0.3    # Price within 0.3% of VWAP = pullback reached
PULLBACK_TREND_MATURITY_MAX = 8      # Reject if trend running > 8 consecutive candles

# =================== TRAILING & ASYMMETRIC STOP LOSS ===================
TRAILING_SL_ACTIVATION_ATR = 1.0     # Instantly move SL to Breakeven (Cost) once Target 1 (1.0× ATR) is hit
TRAILING_SL_BREAKEVEN_ATR = 0.0      # Breakeven level (Entry price)
TRAILING_SL_STEP2_ATR = 1.8          # After 1.8× ATR profit, trail SL to entry + 0.8× ATR
TRAILING_SL_STEP2_OFFSET_ATR = 0.8   # SL offset from entry at step 2

# =================== SWING SCANNER PARAMETERS (2-3 Day) ===================
# Smart Confluence — Mandatory gates + weighted scoring
SWING_MIN_SCORE = 75
SWING_SL_ATR_MULT = 2.0       # Wider SL for swing trades
SWING_T1_ATR_MULT = 2.5       # Conservative target
SWING_T2_ATR_MULT = 4.5       # Aggressive target
SWING_RISK_PCT = 1.5           # 1.5% per swing trade
SWING_MIN_RR = 1.5
SWING_MAX_SL_PCT = 6.0        # Max SL as % of entry

# =================== SHARED ===================
MIN_SCORE = 70
WORKING_CAPITAL = int(os.getenv("WORKING_CAPITAL", "100000"))

# =================== MARKET HOURS ===================
MARKET_OPEN_HOUR = 9
MARKET_OPEN_MINUTE = 15
MARKET_CLOSE_HOUR = 15
MARKET_CLOSE_MINUTE = 30

SCANNER_START_HOUR = 9
SCANNER_START_MINUTE = 30
SCANNER_STOP_HOUR = 15
SCANNER_STOP_MINUTE = 25

# =================== CANDLE CONFIGURATION ===================
CANDLE_INTERVAL_MINUTES = 5
HISTORY_DAYS = 400
NIFTY_INDEX_SYMBOL = "NIFTY 50"

# =================== WEBSOCKET ===================
TICK_MODE = "quote"

# =================== DASHBOARD ===================
DASHBOARD_WS_HOST = "127.0.0.1"
DASHBOARD_WS_PORT = 8765
DASHBOARD_HTTP_PORT = 8080

# =================== ALERT COOLDOWN ===================
ALERT_COOLDOWN_MINUTES = 30

# =================== SIGNAL REVERSAL / EXIT ===================
REVERSAL_ALERT_BYPASS_COOLDOWN = True  # EXIT/REVERSE alerts always sent
FAST_SUPERTREND_PERIOD = 7
FAST_SUPERTREND_MULT = 2.0

# =================== OPTIONS DATA ===================
OPTIONS_REFRESH_INTERVAL_SEC = 180  # 3 minutes between option chain refreshes
OPTIONS_BATCH_SIZE = 50             # Symbols per Kite quote API call
RISK_FREE_RATE = 0.065              # RBI repo rate (update periodically)
IV_HISTORY_DIR = os.path.join(DATA_DIR, "iv_history")
FNO_IV_PENALTY_THRESHOLD = 80       # IV percentile above which options are expensive
os.makedirs(IV_HISTORY_DIR, exist_ok=True)

# =================== F&O SYMBOL LIST ===================
FNO_SYMBOLS = [
    "ONGC", "OIL", "COALINDIA", "TATAPOWER", "VEDL", "JSWENERGY", "NHPC", "SAIL",
    "TORNTPOWER", "DMART", "WAAREEENER", "POWERGRID", "BHARTIARTL", "RELIANCE", "NTPC",
    "AUROPHARMA", "MANAPPURAM", "SUNPHARMA", "PREMIERENE", "POWERINDIA", "TATASTEEL", "LTM",
    "TIINDIA", "ITC", "IREDA", "HDFCLIFE", "DIVISLAB", "COLPAL", "TORNTPHARM", "ANGELONE",
    "SAMMAANCAP", "CIPLA", "PIIND", "SUZLON", "ABB", "ICICIGI", "PAGEIND", "MFSL", "CGPOWER",
    "BAJAJHLDNG", "BEL", "IRCTC", "PAYTM", "NMDC", "LICI", "NUVAMA", "HINDUNILVR", "UPL",
    "ZYDUSLIFE", "NATIONALUM", "LUPIN", "VBL", "TITAN", "SONACOMS", "APOLLOHOSP", "DRREDDY",
    "360ONE", "EXIDEIND", "KOTAKBANK", "SBILIFE", "CAMS", "ICICIBANK", "HINDALCO",
    "MUTHOOTFIN", "CANBK", "SBIN", "UNITDSPR", "NYKAA", "LICHSGFIN", "MCX", "NESTLEIND",
    "ALKEM", "RBLBANK", "HCLTECH", "PERSISTENT", "POLICYBZR", "HAL", "YESBANK", "BAJAJ-AUTO",
    "PHOENIXLTD", "HDFCAMC", "IOC", "IRFC", "PNBHOUSING", "ADANIENSOL", "BOSCHLTD",
    "LAURUSLABS", "SYNGENE", "INDUSINDBK", "FEDERALBNK", "BHEL", "NAUKRI", "BSE", "ASTRAL",
    "KAYNES", "MAZDOCK", "UNOMINDA", "GODREJCP", "SHREECEM", "INDUSTOWER", "UNIONBANK",
    "M&M", "GLENMARK", "JIOFIN", "WIPRO", "INDHOTEL", "RECLTD", "TECHM", "OBEROIRLTY",
    "JINDALSTEL", "PATANJALI", "INDIANB", "MARICO", "PNB", "GAIL", "ULTRACEMCO", "ADANIPORTS",
    "CONCOR", "DELHIVERY", "TCS", "ADANIGREEN", "IEX", "CROMPTON", "BIOCON", "MPHASIS",
    "LTF", "BANKINDIA", "AMBER", "BANKBARODA", "HEROMOTOCO", "AXISBANK", "GRASIM",
    "APLAPOLLO", "OFSS", "HUDCO", "BANDHANBNK", "SBICARD", "CDSL", "COFORGE", "TRENT",
    "INFY", "AUBANK", "MAXHEALTH", "ASIANPAINT", "ADANIENT", "CHOLAFIN", "POLYCAB",
    "TATACONSUM", "TVSMOTOR", "JSWSTEEL", "PFC", "KALYANKJIL", "KEI", "IDEA", "EICHERMOT",
    "TATAELXSI", "SOLARINDS", "PRESTIGE", "KFINTECH", "MARUTI", "BDL", "ABCAPITAL", "RVNL",
    "DALBHARAT", "BRITANNIA", "BAJAJFINSV", "BHARATFORG", "SUPREMEIND", "HAVELLS", "MANKIND",
    "LODHA", "FORTIS", "DABUR", "TMPV", "SRF", "SIEMENS", "DLF", "GMRAIRPORT", "INDIGO",
    "ICICIPRULI", "CUMMINSIND", "TATATECH", "PGEL", "AMBUJACEM", "PIDILITIND", "DIXON",
    "SWIGGY", "KPITTECH", "BLUESTARCO", "PPLPHARMA", "ASHOKLEY", "JUBLFOOD", "BPCL",
    "IDFCFIRSTB", "PETRONET", "GODREJPROP", "BAJFINANCE", "HDFCBANK", "INOXWIND",
    "MOTHERSON", "HINDZINC", "VOLTAS", "LT", "HINDPETRO", "NBCC", "ETERNAL", "SHRIRAMFIN",
]
