"""
Configuration for the Indicator-Based Directional Trading Bot.
Uses 7 technical indicators: RSI, MACD, Stochastic, EMA, OBV, VWAP, ATR.
API keys are loaded from a .env file — never hardcode them here.
"""

import os
from dotenv import load_dotenv  # pyright: ignore[reportMissingImports]

load_dotenv()

# ============================================================
# EXCHANGE API KEYS
# ============================================================

EXCHANGES = {
    "binance": {
        "enabled": False,
        "apiKey": os.getenv("BINANCE_API_KEY", ""),
        "secret": os.getenv("BINANCE_SECRET", ""),
        "us": True,
    },
    "kraken": {
        "enabled": True,
        "apiKey": os.getenv("KRAKEN_API_KEY", ""),
        "secret": os.getenv("KRAKEN_SECRET", ""),
    },
    "coinbaseexchange": {
        "enabled": False,
        "apiKey": os.getenv("COINBASEEXCHANGE_API_KEY", ""),
        "secret": os.getenv("COINBASEEXCHANGE_SECRET", ""),
        "password": os.getenv("COINBASEEXCHANGE_PASSWORD", ""),
    },
    "gemini": {
        "enabled": False,
        "apiKey": os.getenv("GEMINI_API_KEY", ""),
        "secret": os.getenv("GEMINI_SECRET", ""),
    },
    "cryptocom": {
        "enabled": True,
        "apiKey": os.getenv("CRYPTOCOM_API_KEY", ""),
        "secret": os.getenv("CRYPTOCOM_SECRET", ""),
    },
}

# ============================================================
# COINS TO TRADE
# ============================================================

COINS = ["BTC", "ETH", "SOL", "XRP", "LINK", "DOT", "NEAR", "SUI", "LTC", "UNI"]

# Quote currency for trading pairs
QUOTE_CURRENCY = "USDT"

# Fallback quote currencies if USDT isn't available
QUOTE_CURRENCIES = ["USDT", "USD", "USDC"]

# ============================================================
# CANDLE / TIMEFRAME SETTINGS
# ============================================================

# Candle timeframe — "15m" = 15-minute candles
TIMEFRAME = "15m"

# Number of historical candles to fetch for indicator calculation.
# More candles = more accurate indicators but slower startup.
CANDLE_HISTORY = 200

# How often to check for new candles and re-evaluate signals (seconds).
# Should be slightly less than the candle timeframe to catch new candles quickly.
SCAN_INTERVAL = 30

# ============================================================
# TRADING MODE
# ============================================================

# >>> SET THIS TO True TO ACTUALLY PLACE REAL ORDERS <<<
LIVE_TRADING = False

# Maximum trade size in USD per position
MAX_TRADE_USD = 100.0

# ============================================================
# INDICATOR SETTINGS
# ============================================================

# --- 1. RSI (Relative Strength Index) ---
RSI_PERIOD = 14
RSI_OVERBOUGHT = 70    # Above this = overbought, bearish signal
RSI_OVERSOLD = 30      # Below this = oversold, bullish signal

# --- 2. MACD (Moving Average Convergence Divergence) ---
MACD_FAST = 12         # Fast EMA period
MACD_SLOW = 26         # Slow EMA period
MACD_SIGNAL = 9        # Signal line period

# --- 3. Stochastic Oscillator ---
STOCH_K_PERIOD = 14    # %K period
STOCH_D_PERIOD = 3     # %D smoothing period
STOCH_OVERBOUGHT = 80  # Above this = overbought
STOCH_OVERSOLD = 20    # Below this = oversold

# --- 4. EMA (Exponential Moving Average) ---
EMA_FAST = 12          # Fast EMA for trend (~3 hours on 15m candles)
EMA_SLOW = 26          # Slow EMA for trend (~6.5 hours on 15m candles)
EMA_TREND = 50         # Trend EMA (~12.5 hours) — blocks trades against the dominant trend

# --- 5. OBV (On-Balance Volume) ---
# OBV uses its own EMA to detect divergence from price
OBV_EMA_PERIOD = 20

# --- 6. VWAP (Volume Weighted Average Price) ---
# VWAP deviation threshold — how far from VWAP before considering a reversion trade
VWAP_DEVIATION_PCT = 1.5  # percent away from VWAP

# --- 7. Volatility Filter (ATR - Average True Range) ---
ATR_PERIOD = 14
# ATR percentage of price — defines the "tradeable" volatility range
ATR_MIN_PCT = 0.01     # Below this = too quiet, skip (use strict < so 0.02 passes)
ATR_MAX_PCT = 5.0      # Above this = too wild, skip

# ============================================================
# SIGNAL SCORING
# ============================================================

# Each indicator produces a score from -1 (strong sell) to +1 (strong buy).
# These weights control how much each indicator contributes to the final signal.
INDICATOR_WEIGHTS = {
    "rsi": 0.5,
    "macd": 1.2,
    "stochastic": 0.5,
    "ema": 1.5,
    "obv": 1.2,
    "vwap": 0.5,
}

# Minimum combined score to trigger a BUY (0 to max_possible_score)
# With gradient scoring, the max possible is ~6.1 — a threshold of 3.0
# requires broad indicator agreement, filtering out marginal signals.
BUY_THRESHOLD = 3.0

# Minimum combined score (negative) to trigger a SELL
SELL_THRESHOLD = -3.0

# ============================================================
# SIGNAL CONFIRMATION
# ============================================================

# Number of scans to observe before the bot is allowed to trade.
# Prevents jumping in blind on startup — lets indicators stabilize first.
WARMUP_SCANS = 3

# Number of consecutive scans a signal must persist before the bot acts on it.
# If BTC scores above BUY_THRESHOLD for 2 scans in a row, THEN it trades.
# Prevents acting on one-off spikes that disappear the next scan.
CONFIRMATION_SCANS = 3

# ============================================================
# RISK MANAGEMENT
# ============================================================

# Maximum number of trades per hour
MAX_TRADES_PER_HOUR = 10

# Stop the bot if cumulative loss exceeds this (USD)
MAX_CUMULATIVE_LOSS_USD = 50.0

# ATR-based dynamic exits — stop-loss and take-profit scale with volatility
# and guarantee a target real risk:reward ratio after fees.
ATR_SL_MULTIPLIER = 2.0       # stop-loss = 2.0 x ATR — gives trades room to breathe
TARGET_RISK_REWARD = 2.0      # real R:R after fees (1:2 means you need 34% win rate)
MIN_SL_PCT = 1.0              # minimum stop-loss % — 0.75% was too tight for crypto noise

# Trailing stop: ATR-based, only activates after position is meaningfully in profit.
# Prevents normal candle noise from killing positions before they can run.
TRAILING_STOP_ATR_MULT = 2.0  # trail the stop 2x ATR behind the best price
TRAILING_ACTIVATE_ATR = 1.5   # only start trailing after profit exceeds 1.5x ATR

# Per-exchange taker fee (decimal).  Used to calculate fee-aware exits and P&L.
EXCHANGE_FEES = {
    "binance": 0.001,          # 0.10%
    "kraken": 0.0026,          # 0.26%
    "coinbaseexchange": 0.006, # 0.60%
    "gemini": 0.004,           # 0.40%
    "cryptocom": 0.00075,      # 0.075%
}

# Maximum number of open positions at once
MAX_OPEN_POSITIONS = 8
# Maximum positions in the same direction (prevents all-long or all-short wipeouts)
MAX_SAME_DIRECTION = 4

# RSI entry guards — block entries when price is already overextended
RSI_LONG_BLOCK = 80           # don't go long when RSI > 80 (overbought)
RSI_SHORT_BLOCK = 20          # don't go short when RSI < 20 (oversold)

# Cooldown: after a stop-loss, skip this many scans on that coin before re-entering
COOLDOWN_SCANS = 8

# ============================================================
# LOGGING
# ============================================================

LOG_ALL_SIGNALS = True
LOG_FILE = "indicator_bot.log"
COLOR_OUTPUT = True

# ============================================================
# LIVE DASHBOARD
# ============================================================

# Port for the live web dashboard (open http://localhost:8080 in your browser)
DASHBOARD_PORT = 8080
