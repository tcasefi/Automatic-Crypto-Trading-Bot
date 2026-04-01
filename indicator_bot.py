#!/usr/bin/env python3
"""
Indicator-Based Directional Trading Bot
=========================================
Uses 7 technical indicators to generate buy/sell signals on 5-minute candles:
  1. RSI — detect overbought/oversold extremes
  2. MACD — confirm momentum direction
  3. Stochastic — precision entry timing
  4. EMA — trend structure
  5. OBV — real money flow confirmation
  6. VWAP — fair value reference
  7. ATR — volatility filter (when NOT to trade)

Usage:
    python indicator_bot.py              # Run with settings from indicator_config.py
    python indicator_bot.py --dry-run    # Force dry-run mode
    python indicator_bot.py --scan-only  # Analyze once and print signals, then exit

Requirements:
    pip install ccxt pandas numpy colorama
"""

import asyncio
import sys
import time
import logging
from dataclasses import dataclass, field
from typing import Optional

import ccxt.async_support as ccxt
import pandas as pd
import numpy as np
from colorama import Fore, Style, init as colorama_init

import indicator_config as config
from dashboard import DashboardServer

colorama_init()

# ── Logging ───────────────────────────────────────────────────

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.FileHandler(config.LOG_FILE),
        logging.StreamHandler(),
    ],
)
log = logging.getLogger("indicator_bot")

_dashboard_log_buffer: list[str] = []

class _DashboardLogHandler(logging.Handler):
    """Captures log lines into a ring buffer for the live dashboard."""
    def emit(self, record):
        try:
            msg = self.format(record)
            # Strip ANSI color codes for the browser
            import re
            msg = re.sub(r'\x1b\[[0-9;]*m', '', msg)
            _dashboard_log_buffer.append(msg)
            if len(_dashboard_log_buffer) > 100:
                _dashboard_log_buffer.pop(0)
        except Exception:
            pass

_dash_handler = _DashboardLogHandler()
_dash_handler.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] %(message)s"))
log.addHandler(_dash_handler)


# ── Data Classes ──────────────────────────────────────────────

@dataclass
class IndicatorSignals:
    """Output from all 7 indicators for a single coin at a single point in time."""
    coin: str
    exchange: str
    symbol: str
    price: float
    timestamp: float

    # Individual scores: -1 (strong sell) to +1 (strong buy)
    rsi_score: float = 0.0
    macd_score: float = 0.0
    stoch_score: float = 0.0
    ema_score: float = 0.0
    obv_score: float = 0.0
    vwap_score: float = 0.0

    # Volatility filter: True = OK to trade, False = sit out
    volatility_ok: bool = True
    atr_pct: float = 0.0

    # Combined weighted score
    total_score: float = 0.0

    # Trend filter: price vs EMA_TREND — blocks counter-trend trades
    trend_bullish: bool = True   # price above EMA_TREND
    trend_bearish: bool = True   # price below EMA_TREND

    # Raw indicator values for logging
    rsi: float = 0.0
    macd_value: float = 0.0
    macd_signal: float = 0.0
    stoch_k: float = 0.0
    stoch_d: float = 0.0
    ema_fast: float = 0.0
    ema_slow: float = 0.0
    ema_trend_val: float = 0.0
    obv_trend: str = ""
    vwap: float = 0.0


@dataclass
class Position:
    """An open trading position."""
    coin: str
    exchange: str
    symbol: str
    side: str          # "long" or "short"
    entry_price: float
    amount_usd: float
    quantity: float
    entry_time: float
    stop_loss: float
    take_profit: float
    original_sl: float = 0.0
    best_price: float = 0.0
    at_breakeven: bool = False
    trailing_active: bool = False
    atr_value: float = 0.0     # ATR at entry time, used for trailing stop distance
    order_id: Optional[str] = None


@dataclass
class TradeResult:
    coin: str
    exchange: str
    side: str
    entry_price: float
    exit_price: float = 0.0
    profit_usd: float = 0.0
    profit_pct: float = 0.0
    success: bool = False
    reason: str = ""


# ── Indicator Engine ──────────────────────────────────────────

class IndicatorEngine:
    """Calculates all 7 indicators from OHLCV candle data."""

    def calculate(self, df: pd.DataFrame, coin: str, exchange: str, symbol: str) -> Optional[IndicatorSignals]:
        """
        Given a DataFrame of OHLCV candles, compute all indicators and return a signal.
        DataFrame must have columns: open, high, low, close, volume
        """
        if len(df) < config.CANDLE_HISTORY // 2:
            log.warning(f"Not enough candle data for {coin} on {exchange} ({len(df)} candles)")
            return None

        signals = IndicatorSignals(
            coin=coin,
            exchange=exchange,
            symbol=symbol,
            price=float(df["close"].iloc[-1]),
            timestamp=time.time(),
        )

        self._calc_rsi(df, signals)
        self._calc_macd(df, signals)
        self._calc_stochastic(df, signals)
        self._calc_ema(df, signals)
        self._calc_obv(df, signals)
        self._calc_vwap(df, signals)
        self._calc_atr(df, signals)
        self._calc_total_score(signals)

        return signals

    # ── Helper: EMA calculation ─────────────────────────────────

    @staticmethod
    def _ema(series: pd.Series, period: int) -> pd.Series:
        return series.ewm(span=period, adjust=False).mean()

    # ── 1. RSI ────────────────────────────────────────────────

    def _calc_rsi(self, df: pd.DataFrame, sig: IndicatorSignals):
        delta = df["close"].diff()
        gain = delta.where(delta > 0, 0.0)
        loss = (-delta).where(delta < 0, 0.0)

        avg_gain = gain.ewm(alpha=1 / config.RSI_PERIOD, min_periods=config.RSI_PERIOD, adjust=False).mean()
        avg_loss = loss.ewm(alpha=1 / config.RSI_PERIOD, min_periods=config.RSI_PERIOD, adjust=False).mean()

        rs = avg_gain / avg_loss.replace(0, np.nan)
        rsi_series = 100 - (100 / (1 + rs))

        if rsi_series.dropna().empty:
            return

        rsi = float(rsi_series.iloc[-1])
        sig.rsi = rsi

        # Extremes-only scoring — RSI only contributes at genuine overbought/oversold
        # levels.  In the 30-70 neutral zone the score is 0, preventing RSI from
        # producing mild contrarian drag that fights the dominant trend.
        if rsi <= config.RSI_OVERSOLD:
            sig.rsi_score = 0.5 + 0.5 * (config.RSI_OVERSOLD - rsi) / config.RSI_OVERSOLD
        elif rsi >= config.RSI_OVERBOUGHT:
            sig.rsi_score = -(0.5 + 0.5 * (rsi - config.RSI_OVERBOUGHT) / (100 - config.RSI_OVERBOUGHT))
        else:
            sig.rsi_score = 0.0

        sig.rsi_score = max(-1.0, min(1.0, sig.rsi_score))

    # ── 2. MACD ───────────────────────────────────────────────

    def _calc_macd(self, df: pd.DataFrame, sig: IndicatorSignals):
        ema_fast = self._ema(df["close"], config.MACD_FAST)
        ema_slow = self._ema(df["close"], config.MACD_SLOW)
        macd_line = ema_fast - ema_slow
        signal_line = self._ema(macd_line, config.MACD_SIGNAL)
        histogram = macd_line - signal_line

        if macd_line.dropna().empty or signal_line.dropna().empty:
            return

        macd_val = float(macd_line.iloc[-1])
        signal_val = float(signal_line.iloc[-1])
        hist_val = float(histogram.iloc[-1])
        prev_hist = float(histogram.iloc[-2]) if len(histogram) > 1 else 0

        sig.macd_value = macd_val
        sig.macd_signal = signal_val

        # Gradient scoring based on histogram strength, not just above/below
        # Normalize histogram relative to price to make it comparable across coins
        price = sig.price if sig.price > 0 else 1
        norm_hist = (hist_val / price) * 10000  # basis points

        if macd_val > signal_val:
            # Bullish — score scales with histogram strength
            sig.macd_score = min(1.0, 0.3 + abs(norm_hist) * 0.07)
            if prev_hist <= 0 and hist_val > 0:
                # Fresh bullish crossover — bonus
                sig.macd_score = min(1.0, sig.macd_score + 0.3)
        elif macd_val < signal_val:
            # Bearish
            sig.macd_score = max(-1.0, -(0.3 + abs(norm_hist) * 0.07))
            if prev_hist >= 0 and hist_val < 0:
                sig.macd_score = max(-1.0, sig.macd_score - 0.3)
        else:
            sig.macd_score = 0.0

    # ── 3. Stochastic Oscillator ──────────────────────────────

    def _calc_stochastic(self, df: pd.DataFrame, sig: IndicatorSignals):
        period = config.STOCH_K_PERIOD
        low_min = df["low"].rolling(window=period).min()
        high_max = df["high"].rolling(window=period).max()

        denom = high_max - low_min
        k_series = 100 * (df["close"] - low_min) / denom.replace(0, np.nan)
        d_series = k_series.rolling(window=config.STOCH_D_PERIOD).mean()

        if k_series.dropna().empty or d_series.dropna().empty:
            return

        k_val = float(k_series.iloc[-1])
        d_val = float(d_series.iloc[-1])
        prev_k = float(k_series.iloc[-2]) if len(k_series) > 1 else k_val

        sig.stoch_k = k_val
        sig.stoch_d = d_val

        # Gradient scoring — always produces a value, with crossovers as bonuses
        midpoint = 50
        if k_val < config.STOCH_OVERSOLD:
            # Oversold zone — bullish base
            sig.stoch_score = 0.5 + 0.3 * (config.STOCH_OVERSOLD - k_val) / config.STOCH_OVERSOLD
            if k_val > prev_k:
                sig.stoch_score += 0.1  # turning up
            if prev_k <= d_val and k_val > d_val:
                sig.stoch_score = 1.0  # crossover in oversold = max signal
        elif k_val > config.STOCH_OVERBOUGHT:
            # Overbought zone — bearish base
            sig.stoch_score = -(0.5 + 0.3 * (k_val - config.STOCH_OVERBOUGHT) / (100 - config.STOCH_OVERBOUGHT))
            if k_val < prev_k:
                sig.stoch_score -= 0.1
            if prev_k >= d_val and k_val < d_val:
                sig.stoch_score = -1.0
        elif k_val < midpoint:
            # Below midpoint — mild bullish lean
            sig.stoch_score = 0.3 * (midpoint - k_val) / (midpoint - config.STOCH_OVERSOLD)
        else:
            # Above midpoint — mild bearish lean
            sig.stoch_score = -0.3 * (k_val - midpoint) / (config.STOCH_OVERBOUGHT - midpoint)

        sig.stoch_score = max(-1.0, min(1.0, sig.stoch_score))

    # ── 4. EMA (Trend Structure) ──────────────────────────────

    def _calc_ema(self, df: pd.DataFrame, sig: IndicatorSignals):
        ema_fast = self._ema(df["close"], config.EMA_FAST)
        ema_slow = self._ema(df["close"], config.EMA_SLOW)
        ema_trend_period = getattr(config, "EMA_TREND", 50)
        ema_trend = self._ema(df["close"], ema_trend_period)

        if ema_fast.dropna().empty or ema_slow.dropna().empty:
            return

        fast_val = float(ema_fast.iloc[-1])
        slow_val = float(ema_slow.iloc[-1])
        trend_val = float(ema_trend.iloc[-1]) if not ema_trend.dropna().empty else slow_val
        prev_fast = float(ema_fast.iloc[-2]) if len(ema_fast) > 1 else fast_val
        prev_slow = float(ema_slow.iloc[-2]) if len(ema_slow) > 1 else slow_val
        price = sig.price

        sig.ema_fast = fast_val
        sig.ema_slow = slow_val
        sig.ema_trend_val = trend_val

        # Trend filter: price position relative to the long EMA
        sig.trend_bullish = price > trend_val
        sig.trend_bearish = price < trend_val

        # Gradient scoring using EMA separation as a percentage of price
        ema_spread_pct = ((fast_val - slow_val) / slow_val) * 100 if slow_val > 0 else 0

        # Base score from EMA spread direction and magnitude
        sig.ema_score = max(-1.0, min(1.0, ema_spread_pct * 5))  # scale so 0.2% spread = 1.0

        # Bonus/penalty for price position relative to fast EMA
        if price > fast_val and fast_val > slow_val:
            sig.ema_score = min(1.0, sig.ema_score + 0.2)  # price confirming uptrend
        elif price < fast_val and fast_val < slow_val:
            sig.ema_score = max(-1.0, sig.ema_score - 0.2)  # price confirming downtrend

        # Fresh cross bonus
        if prev_fast <= prev_slow and fast_val > slow_val:
            sig.ema_score = min(1.0, sig.ema_score + 0.3)
        elif prev_fast >= prev_slow and fast_val < slow_val:
            sig.ema_score = max(-1.0, sig.ema_score - 0.3)

    # ── 5. OBV (On-Balance Volume) ────────────────────────────

    def _calc_obv(self, df: pd.DataFrame, sig: IndicatorSignals):
        # OBV: add volume on up days, subtract on down days
        direction = np.sign(df["close"].diff())
        obv_series = (direction * df["volume"]).cumsum()

        if obv_series.dropna().empty:
            return

        obv_ema = self._ema(obv_series, config.OBV_EMA_PERIOD)

        obv_val = float(obv_series.iloc[-1])
        obv_ema_val = float(obv_ema.iloc[-1])

        # Measure OBV trend strength as % deviation from its EMA
        if obv_ema_val != 0:
            obv_deviation = (obv_val - obv_ema_val) / abs(obv_ema_val)
        else:
            obv_deviation = 0

        # Price direction over last 5 candles
        price_change_pct = 0
        if len(df) > 5:
            price_change_pct = (float(df["close"].iloc[-1]) - float(df["close"].iloc[-5])) / float(df["close"].iloc[-5]) * 100

        price_up = price_change_pct > 0
        obv_up = obv_val > obv_ema_val

        # Gradient OBV score based on deviation strength
        obv_strength = max(-1.0, min(1.0, obv_deviation * 5))

        if price_up and obv_up:
            sig.obv_score = abs(obv_strength)
            sig.obv_trend = "confirmed_up"
        elif not price_up and not obv_up:
            sig.obv_score = -abs(obv_strength)
            sig.obv_trend = "confirmed_down"
        elif price_up and not obv_up:
            # Bearish divergence: price rising without volume — penalize longs
            sig.obv_score = -0.4
            sig.obv_trend = "bearish_div"
        elif not price_up and obv_up:
            # Bullish divergence: price falling but volume accumulating — penalize shorts
            sig.obv_score = 0.4
            sig.obv_trend = "bullish_div"

        sig.obv_score = max(-1.0, min(1.0, sig.obv_score))

    # ── 6. VWAP (Volume Weighted Average Price) ───────────────

    def _calc_vwap(self, df: pd.DataFrame, sig: IndicatorSignals):
        typical_price = (df["high"] + df["low"] + df["close"]) / 3
        cum_vol = df["volume"].cumsum()
        cum_tp_vol = (typical_price * df["volume"]).cumsum()

        if float(cum_vol.iloc[-1]) == 0:
            return

        vwap = float(cum_tp_vol.iloc[-1] / cum_vol.iloc[-1])
        sig.vwap = vwap
        price = sig.price

        deviation_pct = ((price - vwap) / vwap) * 100

        if abs(deviation_pct) > config.VWAP_DEVIATION_PCT:
            # Far from VWAP — mean reversion signal (fade the move)
            # Score scales with how far past the deviation threshold we are
            excess = abs(deviation_pct) - config.VWAP_DEVIATION_PCT
            reversion_strength = min(1.0, 0.5 + excess * 0.3)
            sig.vwap_score = -reversion_strength if deviation_pct > 0 else reversion_strength
        else:
            # Within normal range — gradient based on position relative to VWAP
            # Positive = above VWAP (bullish bias), negative = below (bearish)
            sig.vwap_score = (deviation_pct / config.VWAP_DEVIATION_PCT) * 0.5

    # ── 7. ATR Volatility Filter ──────────────────────────────

    def _calc_atr(self, df: pd.DataFrame, sig: IndicatorSignals):
        high_low = df["high"] - df["low"]
        high_close = (df["high"] - df["close"].shift(1)).abs()
        low_close = (df["low"] - df["close"].shift(1)).abs()

        true_range = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)
        atr_series = true_range.rolling(window=config.ATR_PERIOD).mean()

        if atr_series.dropna().empty:
            return

        atr = float(atr_series.iloc[-1])
        price = sig.price

        if price > 0:
            atr_pct = (atr / price) * 100
        else:
            atr_pct = 0

        sig.atr_pct = atr_pct

        if atr_pct < config.ATR_MIN_PCT:
            sig.volatility_ok = False
        elif atr_pct > config.ATR_MAX_PCT:
            sig.volatility_ok = False
        else:
            sig.volatility_ok = True

    # ── Combined Score ────────────────────────────────────────

    @staticmethod
    def _safe(val: float) -> float:
        """Replace NaN/Inf with 0 so bad indicator data doesn't poison the score."""
        if np.isnan(val) or np.isinf(val):
            return 0.0
        return val

    def _calc_total_score(self, sig: IndicatorSignals):
        # Sanitize all scores — if any indicator produced NaN (e.g. from
        # Gemini's dead candles), replace with 0 instead of corrupting the total
        sig.rsi_score = self._safe(sig.rsi_score)
        sig.macd_score = self._safe(sig.macd_score)
        sig.stoch_score = self._safe(sig.stoch_score)
        sig.ema_score = self._safe(sig.ema_score)
        sig.obv_score = self._safe(sig.obv_score)
        sig.vwap_score = self._safe(sig.vwap_score)

        # MACD defers to EMA — only contribute when confirming the trend.
        # When they disagree (e.g. momentum bounce inside a downtrend),
        # MACD scores 0 so it doesn't cancel out the trend signal.
        if sig.ema_score > 0 and sig.macd_score < 0:
            sig.macd_score = 0.0
        elif sig.ema_score < 0 and sig.macd_score > 0:
            sig.macd_score = 0.0

        weights = config.INDICATOR_WEIGHTS
        sig.total_score = (
            sig.rsi_score * weights.get("rsi", 1.0)
            + sig.macd_score * weights.get("macd", 1.0)
            + sig.stoch_score * weights.get("stochastic", 1.0)
            + sig.ema_score * weights.get("ema", 1.0)
            + sig.obv_score * weights.get("obv", 1.0)
            + sig.vwap_score * weights.get("vwap", 1.0)
        )


# ── Exchange Manager ──────────────────────────────────────────

class ExchangeManager:
    """Manages exchange connections and order placement."""

    def __init__(self):
        self.exchanges: dict[str, ccxt.Exchange] = {}
        self.symbol_map: dict[str, dict[str, str]] = {}
        self._connect_errors: dict[str, str] = {}

    async def initialize(self):
        for name, cfg in config.EXCHANGES.items():
            if not cfg.get("enabled", False):
                log.info(f"Skipping {name} (disabled)")
                continue

            try:
                exchange_id = name
                if name == "binance" and cfg.get("us", False):
                    exchange_id = "binanceus"

                exchange_class = getattr(ccxt, exchange_id)
                exchange = exchange_class({
                    "apiKey": cfg["apiKey"],
                    "secret": cfg["secret"],
                    "password": cfg.get("password"),
                    "enableRateLimit": True,
                    "options": {"defaultType": "spot"},
                })

                log.info(f"Loading markets for {name}...")
                await exchange.load_markets()
                self.exchanges[name] = exchange
                log.info(f"✓ {name}: {len(exchange.markets)} markets loaded")

            except Exception as e:
                self._connect_errors[name] = str(e)
                log.error(f"✗ Failed to connect to {name}: {e}")

        if not self.exchanges:
            log.error("No exchanges connected. Exiting.")
            await self.close_all()
            sys.exit(1)

        self._build_symbol_map()

    def _build_symbol_map(self):
        for coin in config.COINS:
            self.symbol_map[coin] = {}
            for name, exchange in self.exchanges.items():
                for quote in config.QUOTE_CURRENCIES:
                    symbol = f"{coin}/{quote}"
                    if symbol in exchange.markets:
                        self.symbol_map[coin][name] = symbol
                        break

        for coin, mapping in self.symbol_map.items():
            if mapping:
                pairs = ", ".join(f"{ex}: {sym}" for ex, sym in mapping.items())
                log.info(f"  {coin} → {pairs}")

    async def fetch_candles(self, exchange_name: str, symbol: str) -> Optional[pd.DataFrame]:
        """Fetch OHLCV candles and return as DataFrame."""
        try:
            exchange = self.exchanges[exchange_name]

            # For Gemini: pass a 'since' timestamp because its API ignores the
            # 'limit' parameter and returns a fixed number of candles.
            # By requesting from further back, we get more useful history.
            since = None
            if exchange_name == "gemini":
                # Request candles starting from CANDLE_HISTORY * timeframe ago
                timeframe_ms = exchange.parse_timeframe(config.TIMEFRAME) * 1000
                since = int(time.time() * 1000) - (config.CANDLE_HISTORY * timeframe_ms)

            ohlcv = await exchange.fetch_ohlcv(
                symbol, timeframe=config.TIMEFRAME,
                limit=config.CANDLE_HISTORY, since=since
            )

            if not ohlcv or len(ohlcv) < 50:
                return None

            df = pd.DataFrame(ohlcv, columns=["timestamp", "open", "high", "low", "close", "volume"])
            df["timestamp"] = pd.to_datetime(df["timestamp"], unit="ms")

            # Filter out dead candles where high == low (no real price movement)
            # These produce NaN in indicators and distort ATR
            price_range = df["high"] - df["low"]
            dead_candle_pct = (price_range == 0).sum() / len(df) * 100
            if dead_candle_pct > 80:
                log.debug(
                    f"Skipping {symbol} on {exchange_name}: "
                    f"{dead_candle_pct:.0f}% of candles have no price range (bad data)"
                )
                return None

            return df

        except Exception as e:
            log.debug(f"Error fetching candles for {symbol} on {exchange_name}: {e}")
            return None

    async def fetch_live_ticker(self, exchange_name: str, symbol: str) -> Optional[dict]:
        """Fetch the current live ticker (latest price data) for a symbol."""
        try:
            exchange = self.exchanges[exchange_name]
            ticker = await exchange.fetch_ticker(symbol)
            return ticker
        except Exception as e:
            log.debug(f"Error fetching ticker for {symbol} on {exchange_name}: {e}")
            return None

    async def place_order(
        self, exchange_name: str, symbol: str, side: str, amount_usd: float, price: float
    ) -> dict:
        exchange = self.exchanges[exchange_name]
        quantity = amount_usd / price

        market = exchange.markets.get(symbol)
        if market and market.get("limits", {}).get("amount", {}).get("min"):
            min_amount = market["limits"]["amount"]["min"]
            if quantity < min_amount:
                raise ValueError(
                    f"Trade size {quantity} below minimum {min_amount} for {symbol} on {exchange_name}"
                )

        quantity = exchange.amount_to_precision(symbol, quantity)

        order = await exchange.create_limit_order(
            symbol=symbol,
            side=side,
            amount=float(quantity),
            price=price,
        )
        return order

    async def close_all(self):
        for name, exchange in self.exchanges.items():
            try:
                await exchange.close()
            except Exception:
                pass


# ── Trading Engine ────────────────────────────────────────────

class TradingEngine:
    """Makes trading decisions based on indicator signals."""

    def __init__(self, manager: ExchangeManager, live: bool = False):
        self.manager = manager
        self.indicator_engine = IndicatorEngine()
        self.live = live
        self.positions: list[Position] = []
        self.trade_log: list[TradeResult] = []
        self.hourly_trades: list[float] = []
        self.cumulative_pnl: float = 0.0
        # Cache: tracks the last candle timestamp per exchange+symbol
        # so we skip recalculation if no new candle has arrived
        self._last_candle_ts: dict[str, float] = {}
        self._last_signals: dict[str, IndicatorSignals] = {}
        # Warmup: count scans before allowing trades
        self.scan_count: int = 0
        # Signal confirmation: track consecutive signal counts per coin
        # Key: "coin:exchange", Value: consecutive count (positive = buy, negative = sell)
        self._signal_streak: dict[str, int] = {}
        # Cooldown: after a stop-loss, skip N scans on that coin before re-entering
        # Key: "coin", Value: scan number when cooldown expires
        self._cooldown_until: dict[str, int] = {}

    async def analyze_coin(self, coin: str) -> list[IndicatorSignals]:
        """Fetch candles + live ticker, compute indicators for a coin on all exchanges.

        How it works:
        - Fetches the last 200 CLOSED candles (stable historical data)
        - Fetches the current live ticker (real-time price)
        - Builds a partial "live candle" from the ticker and appends it to the DataFrame
        - Runs all 7 indicators on the combined data

        This means the last 199 candles anchor the indicators for stability,
        while the live candle at the tip reacts instantly to price changes.
        Even between 5-minute candle closes, the bot sees what's happening NOW.
        """
        mapping = self.manager.symbol_map.get(coin, {})
        signals = []

        for exchange_name, symbol in mapping.items():
            # Step 1: Get the closed candle history (cached if unchanged)
            df = await self.manager.fetch_candles(exchange_name, symbol)
            if df is None:
                continue

            cache_key = f"{exchange_name}:{symbol}"

            # Step 2: Fetch the live ticker for real-time price
            ticker = await self.manager.fetch_live_ticker(exchange_name, symbol)

            if ticker and ticker.get("last") and ticker["last"] > 0:
                live_price = float(ticker["last"])
                live_high = float(ticker.get("high") or live_price)
                live_low = float(ticker.get("low") or live_price)
                live_volume = float(ticker.get("baseVolume") or 0)

                # Build a partial candle representing "right now"
                # Use the last closed candle's close as this candle's open
                last_close = float(df["close"].iloc[-1])
                live_candle = pd.DataFrame([{
                    "timestamp": pd.Timestamp.now(),
                    "open": last_close,
                    "high": max(last_close, live_price, live_high),
                    "low": min(last_close, live_price, live_low),
                    "close": live_price,
                    "volume": live_volume * 0.1,  # scale down since candle is incomplete
                }])

                # Append live candle to the closed candle history
                df_with_live = pd.concat([df, live_candle], ignore_index=True)
            else:
                # No ticker available — just use closed candles
                df_with_live = df

            # Step 3: Run indicators on the combined data
            sig = self.indicator_engine.calculate(df_with_live, coin, exchange_name, symbol)
            if sig:
                self._last_signals[cache_key] = sig
                signals.append(sig)

        return signals

    def _check_safety(self, side: str = "") -> Optional[str]:
        cutoff = time.time() - 3600
        self.hourly_trades = [t for t in self.hourly_trades if t > cutoff]
        if len(self.hourly_trades) >= config.MAX_TRADES_PER_HOUR:
            return f"Rate limit: {len(self.hourly_trades)} trades/hour (max {config.MAX_TRADES_PER_HOUR})"

        if self.cumulative_pnl < -config.MAX_CUMULATIVE_LOSS_USD:
            return f"Loss limit: P&L ${self.cumulative_pnl:.2f} (max loss ${config.MAX_CUMULATIVE_LOSS_USD})"

        if len(self.positions) >= config.MAX_OPEN_POSITIONS:
            return f"Position limit: {len(self.positions)} open (max {config.MAX_OPEN_POSITIONS})"

        if side:
            max_dir = getattr(config, "MAX_SAME_DIRECTION", 2)
            same_dir = sum(1 for p in self.positions if p.side == side)
            if same_dir >= max_dir:
                return f"Direction limit: {same_dir} {side}s open (max {max_dir})"

        return None

    async def evaluate_and_trade(self, sig: IndicatorSignals):
        """Decide whether to open or close a position based on signals."""

        # Data quality guard — extreme readings suggest stale/broken candle data
        if sig.rsi < 5 or sig.rsi > 95 or sig.stoch_k < 2:
            log.info(
                f"⚠️ {sig.coin} on {sig.exchange}: bad data (RSI:{sig.rsi:.0f} Stoch:{sig.stoch_k:.0f}) — skipping")
            return

        # First check: volatility filter — if not OK, don't trade
        if not sig.volatility_ok:
            if config.LOG_ALL_SIGNALS:
                log.info(
                    f"⏸  {sig.coin} on {sig.exchange}: ATR {sig.atr_pct:.2f}% — "
                    f"volatility outside range [{config.ATR_MIN_PCT}%-{config.ATR_MAX_PCT}%], skipping"
                )
            return

        # Check exit for position on this coin+exchange only (avoids duplicate checks)
        existing = [p for p in self.positions if p.coin == sig.coin and p.exchange == sig.exchange]

        for pos in existing:
            await self._check_exit(pos, sig.price)

        # Also include positions on other exchanges for the "existing" stacking guard
        existing = [p for p in self.positions if p.coin == sig.coin]

        # Warmup check — observe the market before committing any trades
        warmup_scans = getattr(config, "WARMUP_SCANS", 3)
        if self.scan_count <= warmup_scans:
            if config.LOG_ALL_SIGNALS:
                remaining = warmup_scans - self.scan_count + 1
                log.info(
                    f"🔍 {sig.coin} on {sig.exchange} @ ${sig.price:,.2f} | "
                    f"Score: {sig.total_score:+.2f} | "
                    f"WARMUP ({remaining} scans left before trading)"
                )
            return

        # Already have a position on this coin? Don't stack.
        if existing:
            return

        # Cooldown: skip this coin if recently stopped out
        cooldown_scans = getattr(config, "COOLDOWN_SCANS", 5)
        cooldown_until = self._cooldown_until.get(sig.coin, 0)
        if self.scan_count < cooldown_until:
            if config.LOG_ALL_SIGNALS:
                remaining = cooldown_until - self.scan_count
                log.info(
                    f"❄️ {sig.coin} on {sig.exchange}: cooldown ({remaining} scans left after stop-loss)")
            return

        # Signal confirmation — track consecutive buy/sell signals
        streak_key = f"{sig.coin}:{sig.exchange}"
        confirmation_needed = getattr(config, "CONFIRMATION_SCANS", 2)

        if sig.total_score >= config.BUY_THRESHOLD:
            # Trend filter — don't go long when price is below the dominant trend EMA
            if not sig.trend_bullish:
                log.info(
                    f"🚫 {sig.coin} on {sig.exchange}: LONG blocked — price below EMA{getattr(config, 'EMA_TREND', 50)} trend")
                self._signal_streak[streak_key] = 0
                return

            # RSI extreme guard — don't go long into overbought territory
            rsi_long_cap = getattr(config, "RSI_LONG_BLOCK", 80)
            if sig.rsi > rsi_long_cap:
                log.info(
                    f"🚫 {sig.coin} on {sig.exchange}: LONG blocked — RSI {sig.rsi:.0f} > {rsi_long_cap} (overbought)")
                self._signal_streak[streak_key] = 0
                return

            # Bullish signal — increment positive streak
            prev = self._signal_streak.get(streak_key, 0)
            self._signal_streak[streak_key] = max(1, prev + 1) if prev > 0 else 1
            streak = self._signal_streak[streak_key]

            if streak >= confirmation_needed:
                safety_msg = self._check_safety(side="long")
                if safety_msg:
                    log.debug(f"⛔ {safety_msg}")
                    return
                await self._open_position(sig, "long")
                self._signal_streak[streak_key] = 0  # reset after trading
            else:
                log.info(
                    f"⏳ {sig.coin} on {sig.exchange} @ ${sig.price:,.2f} | "
                    f"Score: {sig.total_score:+.2f} BUY signal | "
                    f"Confirming: {streak}/{confirmation_needed} scans"
                )

        elif sig.total_score <= config.SELL_THRESHOLD:
            # Trend filter — don't go short when price is above the dominant trend EMA
            if not sig.trend_bearish:
                log.info(
                    f"🚫 {sig.coin} on {sig.exchange}: SHORT blocked — price above EMA{getattr(config, 'EMA_TREND', 50)} trend")
                self._signal_streak[streak_key] = 0
                return

            # RSI extreme guard — don't go short into oversold territory
            rsi_short_floor = getattr(config, "RSI_SHORT_BLOCK", 20)
            if sig.rsi < rsi_short_floor:
                log.info(
                    f"🚫 {sig.coin} on {sig.exchange}: SHORT blocked — RSI {sig.rsi:.0f} < {rsi_short_floor} (oversold)")
                self._signal_streak[streak_key] = 0
                return

            # Bearish signal — increment negative streak
            prev = self._signal_streak.get(streak_key, 0)
            self._signal_streak[streak_key] = min(-1, prev - 1) if prev < 0 else -1
            streak = abs(self._signal_streak[streak_key])

            if streak >= confirmation_needed:
                safety_msg = self._check_safety(side="short")
                if safety_msg:
                    log.debug(f"⛔ {safety_msg}")
                    return
                await self._open_position(sig, "short")
                self._signal_streak[streak_key] = 0
            else:
                log.info(
                    f"⏳ {sig.coin} on {sig.exchange} @ ${sig.price:,.2f} | "
                    f"Score: {sig.total_score:+.2f} SELL signal | "
                    f"Confirming: {streak}/{confirmation_needed} scans"
                )

        else:
            # No signal — reset streak for this coin
            self._signal_streak[streak_key] = 0

            if config.LOG_ALL_SIGNALS:
                direction = "neutral"
                if sig.total_score > 0:
                    direction = "leaning bullish"
                elif sig.total_score < 0:
                    direction = "leaning bearish"
                log.info(
                    f"👀 {sig.coin} on {sig.exchange} @ ${sig.price:,.2f} | "
                    f"Score: {sig.total_score:+.2f} ({direction}) | "
                    f"RSI:{sig.rsi:.0f} MACD:{sig.macd_score:+.1f} Stoch:{sig.stoch_k:.0f} "
                    f"EMA:{sig.ema_score:+.1f} OBV:{sig.obv_trend} VWAP:{sig.vwap_score:+.1f}"
                )

    async def _open_position(self, sig: IndicatorSignals, side: str):
        """Open a new position."""
        # Score-proportional sizing: 50% at threshold, 100% at 2x threshold
        threshold = config.BUY_THRESHOLD if side == "long" else abs(config.SELL_THRESHOLD)
        score_abs = abs(sig.total_score)
        size_ratio = min(1.0, max(0.5, (score_abs - threshold) / threshold + 0.5))
        trade_usd = config.MAX_TRADE_USD * size_ratio
        quantity = trade_usd / sig.price

        # ATR-based dynamic exits with fee-aware R:R guarantee
        fee_rate = getattr(config, "EXCHANGE_FEES", {}).get(sig.exchange, 0.002)
        round_trip_fee_pct = fee_rate * 2 * 100  # both entry and exit, as percentage

        atr_sl_mult = getattr(config, "ATR_SL_MULTIPLIER", 2.0)
        target_rr = getattr(config, "TARGET_RISK_REWARD", 2.0)

        sl_pct = sig.atr_pct * atr_sl_mult
        min_sl = getattr(config, "MIN_SL_PCT", 1.0)
        sl_pct = max(sl_pct, min_sl)
        tp_pct = (sl_pct + round_trip_fee_pct) * target_rr + round_trip_fee_pct

        # Store the actual ATR value (in price units) for trailing stop calculation
        atr_price_value = sig.price * (sig.atr_pct / 100)

        if side == "long":
            stop_loss = sig.price * (1 - sl_pct / 100)
            take_profit = sig.price * (1 + tp_pct / 100)
        else:
            stop_loss = sig.price * (1 + sl_pct / 100)
            take_profit = sig.price * (1 - tp_pct / 100)

        color = Fore.GREEN if side == "long" else Fore.RED
        action = "LONG" if side == "long" else "SHORT"

        if not self.live:
            # Dry run
            log.info(
                f"{color}🧪 DRY RUN {action}: {sig.coin} on {sig.exchange} @ ${sig.price:,.2f} (${trade_usd:.0f}){Style.RESET_ALL} | "
                f"Score: {sig.total_score:+.2f} | "
                f"SL: ${stop_loss:,.2f} ({sl_pct:.2f}%) TP: ${take_profit:,.2f} ({tp_pct:.2f}%) Fee: {round_trip_fee_pct:.2f}% | "
                f"RSI:{sig.rsi:.0f} MACD:{sig.macd_score:+.1f} Stoch:{sig.stoch_k:.0f}/{sig.stoch_d:.0f} "
                f"EMA:{sig.ema_score:+.1f} OBV:{sig.obv_trend} VWAP:{sig.vwap_score:+.1f} ATR:{sig.atr_pct:.2f}%"
            )

            pos = Position(
                coin=sig.coin,
                exchange=sig.exchange,
                symbol=sig.symbol,
                side=side,
                entry_price=sig.price,
                amount_usd=trade_usd,
                quantity=quantity,
                entry_time=time.time(),
                stop_loss=stop_loss,
                take_profit=take_profit,
                original_sl=stop_loss,
                best_price=sig.price,
                atr_value=atr_price_value,
            )
            self.positions.append(pos)
            self.hourly_trades.append(time.time())

        else:
            # Live trading
            try:
                order_side = "buy" if side == "long" else "sell"
                order = await self.manager.place_order(
                    sig.exchange, sig.symbol, order_side, trade_usd, sig.price
                )

                log.info(
                    f"{color}✅ LIVE {action}: {sig.coin} on {sig.exchange} @ ${sig.price:,.2f}{Style.RESET_ALL} | "
                    f"Score: {sig.total_score:+.2f} | Order: {order.get('id')}"
                )

                pos = Position(
                    coin=sig.coin,
                    exchange=sig.exchange,
                    symbol=sig.symbol,
                    side=side,
                    entry_price=sig.price,
                    amount_usd=trade_usd,
                    quantity=quantity,
                    entry_time=time.time(),
                    stop_loss=stop_loss,
                    take_profit=take_profit,
                    original_sl=stop_loss,
                    best_price=sig.price,
                    atr_value=atr_price_value,
                    order_id=order.get("id"),
                )
                self.positions.append(pos)
                self.hourly_trades.append(time.time())

            except Exception as e:
                log.error(f"❌ Failed to open {side} on {sig.coin}: {e}")

    async def _check_exit(self, pos: Position, current_price: float):
        """Check SL/TP, update ATR-based trailing stop and breakeven."""
        fee_rate = getattr(config, "EXCHANGE_FEES", {}).get(pos.exchange, 0.002)
        round_trip_fee_pct = fee_rate * 2 * 100

        # ATR-based trailing: trail distance = ATR * multiplier
        trail_atr_mult = getattr(config, "TRAILING_STOP_ATR_MULT", 2.0)
        activate_atr_mult = getattr(config, "TRAILING_ACTIVATE_ATR", 1.5)
        trail_distance = pos.atr_value * trail_atr_mult if pos.atr_value > 0 else pos.entry_price * 0.015
        activate_distance = pos.atr_value * activate_atr_mult if pos.atr_value > 0 else pos.entry_price * 0.01

        if pos.side == "long":
            pnl_pct = ((current_price - pos.entry_price) / pos.entry_price) * 100
            profit_distance = current_price - pos.entry_price

            # Activate trailing only after meaningful profit
            if not pos.trailing_active and profit_distance >= activate_distance:
                pos.trailing_active = True
                log.info(f"📐 {pos.coin} on {pos.exchange}: trailing stop activated (profit: {pnl_pct:+.2f}%)")

            # Track best price and move trailing stop only when active
            if current_price > pos.best_price:
                pos.best_price = current_price
            if pos.trailing_active:
                trail_sl = pos.best_price - trail_distance
                if trail_sl > pos.stop_loss:
                    pos.stop_loss = trail_sl

            # Breakeven: once profit covers fees, move SL to entry
            if not pos.at_breakeven and pnl_pct > round_trip_fee_pct:
                breakeven_sl = pos.entry_price * (1 + round_trip_fee_pct / 100)
                if breakeven_sl > pos.stop_loss:
                    pos.stop_loss = breakeven_sl
                pos.at_breakeven = True
                log.info(f"🔒 {pos.coin} on {pos.exchange}: SL moved to breakeven (${pos.stop_loss:,.2f})")

            dist_sl = ((current_price - pos.stop_loss) / pos.entry_price) * 100
            dist_tp = ((pos.take_profit - current_price) / pos.entry_price) * 100

            if current_price <= pos.stop_loss:
                if pos.trailing_active and pos.stop_loss > pos.original_sl:
                    reason = "trailing-stop"
                elif pos.at_breakeven and pos.stop_loss > pos.original_sl:
                    reason = "breakeven-stop"
                else:
                    reason = "stop-loss"
                await self._close_position(pos, current_price, reason)
                return
            elif current_price >= pos.take_profit:
                await self._close_position(pos, current_price, "take-profit")
                return

        else:  # short
            pnl_pct = ((pos.entry_price - current_price) / pos.entry_price) * 100
            profit_distance = pos.entry_price - current_price

            if not pos.trailing_active and profit_distance >= activate_distance:
                pos.trailing_active = True
                log.info(f"📐 {pos.coin} on {pos.exchange}: trailing stop activated (profit: {pnl_pct:+.2f}%)")

            if current_price < pos.best_price:
                pos.best_price = current_price
            if pos.trailing_active:
                trail_sl = pos.best_price + trail_distance
                if trail_sl < pos.stop_loss:
                    pos.stop_loss = trail_sl

            if not pos.at_breakeven and pnl_pct > round_trip_fee_pct:
                breakeven_sl = pos.entry_price * (1 - round_trip_fee_pct / 100)
                if breakeven_sl < pos.stop_loss:
                    pos.stop_loss = breakeven_sl
                pos.at_breakeven = True
                log.info(f"🔒 {pos.coin} on {pos.exchange}: SL moved to breakeven (${pos.stop_loss:,.2f})")

            dist_sl = ((pos.stop_loss - current_price) / pos.entry_price) * 100
            dist_tp = ((current_price - pos.take_profit) / pos.entry_price) * 100

            if current_price >= pos.stop_loss:
                if pos.trailing_active and pos.stop_loss < pos.original_sl:
                    reason = "trailing-stop"
                elif pos.at_breakeven and pos.stop_loss < pos.original_sl:
                    reason = "breakeven-stop"
                else:
                    reason = "stop-loss"
                await self._close_position(pos, current_price, reason)
                return
            elif current_price <= pos.take_profit:
                await self._close_position(pos, current_price, "take-profit")
                return

        if config.LOG_ALL_SIGNALS:
            color = Fore.GREEN if pnl_pct > 0 else Fore.RED
            be_tag = " BE" if pos.at_breakeven else ""
            trail_tag = " TR" if pos.trailing_active else ""
            log.info(
                f"{color}📍 {pos.side.upper()} {pos.coin} on {pos.exchange}: "
                f"${pos.entry_price:,.2f} → ${current_price:,.2f} ({pnl_pct:+.2f}%) | "
                f"SL: {dist_sl:.2f}% away{be_tag}{trail_tag} | TP: {dist_tp:.2f}% away{Style.RESET_ALL}"
            )

    async def _close_position(self, pos: Position, exit_price: float, reason: str):
        """Close a position and log the result (fee-aware P&L)."""
        fee_rate = getattr(config, "EXCHANGE_FEES", {}).get(pos.exchange, 0.002)
        round_trip_fee_pct = fee_rate * 2 * 100

        if pos.side == "long":
            raw_pct = ((exit_price - pos.entry_price) / pos.entry_price) * 100
        else:
            raw_pct = ((pos.entry_price - exit_price) / pos.entry_price) * 100

        profit_pct = raw_pct - round_trip_fee_pct
        profit_usd = pos.amount_usd * (profit_pct / 100)

        color = Fore.GREEN if profit_usd > 0 else Fore.RED

        if not self.live:
            log.info(
                f"{color}🧪 DRY CLOSE {pos.side.upper()} {pos.coin} on {pos.exchange}: "
                f"${pos.entry_price:,.2f} → ${exit_price:,.2f} | "
                f"{reason} | P&L: ${profit_usd:+.2f} ({profit_pct:+.2f}%){Style.RESET_ALL}"
            )
        else:
            try:
                close_side = "sell" if pos.side == "long" else "buy"
                await self.manager.place_order(
                    pos.exchange, pos.symbol, close_side, pos.amount_usd, exit_price
                )
                log.info(
                    f"{color}✅ CLOSED {pos.side.upper()} {pos.coin} on {pos.exchange}: "
                    f"${pos.entry_price:,.2f} → ${exit_price:,.2f} | "
                    f"{reason} | P&L: ${profit_usd:+.2f} ({profit_pct:+.2f}%){Style.RESET_ALL}"
                )
            except Exception as e:
                log.error(f"❌ Failed to close {pos.coin} position: {e}")

        result = TradeResult(
            coin=pos.coin,
            exchange=pos.exchange,
            side=pos.side,
            entry_price=pos.entry_price,
            exit_price=exit_price,
            profit_usd=profit_usd,
            profit_pct=profit_pct,
            success=True,
            reason=reason,
        )
        self.trade_log.append(result)
        self.cumulative_pnl += profit_usd

        # Set cooldown on stop-loss exits
        if "stop" in reason:
            cooldown_scans = getattr(config, "COOLDOWN_SCANS", 5)
            self._cooldown_until[pos.coin] = self.scan_count + cooldown_scans

        # Remove from open positions
        self.positions = [p for p in self.positions if p is not pos]


# ── Main Bot ──────────────────────────────────────────────────

class IndicatorBot:
    """Main bot orchestrator."""

    def __init__(self, dry_run: bool = False, scan_only: bool = False):
        self.manager = ExchangeManager()
        self.scan_only = scan_only

        if dry_run:
            self.live = False
        else:
            self.live = config.LIVE_TRADING

        self.engine = TradingEngine(self.manager, live=self.live)
        dash_port = getattr(config, "DASHBOARD_PORT", 8080)
        self.dashboard = DashboardServer(port=dash_port)

        self._start_time = time.time()
        self._pnl_history: list[dict] = []
        self._score_history: dict[str, list[float]] = {}
        self._log_buffer: list[str] = []
        self._prev_trade_count = 0
        self._prev_breakeven_set: set[str] = set()
        self._events: list[dict] = []

    async def start(self):
        mode = "🔴 LIVE TRADING" if self.live else "🟢 DRY RUN (no real trades)"
        log.info("=" * 60)
        log.info("  Indicator-Based Directional Trading Bot")
        log.info(f"  Mode: {mode}")
        log.info(f"  Coins: {', '.join(config.COINS)}")
        log.info(f"  Timeframe: {config.TIMEFRAME}")
        log.info(f"  Max Trade: ${config.MAX_TRADE_USD}")
        log.info(f"  Buy Threshold: {config.BUY_THRESHOLD} | Sell Threshold: {config.SELL_THRESHOLD}")
        atr_mult = getattr(config, "ATR_SL_MULTIPLIER", 1.5)
        target_rr = getattr(config, "TARGET_RISK_REWARD", 2.0)
        log.info(f"  Exits: ATR x{atr_mult} SL, {target_rr}:1 R:R (fee-aware, dynamic per trade)")
        log.info("=" * 60)
        log.info("  Indicators: RSI, MACD, Stochastic, EMA, OBV, VWAP, ATR")
        log.info("=" * 60)

        await self.manager.initialize()

        if not self.scan_only:
            self.dashboard.set_close_handler(self._manual_close)
            await self.dashboard.start()

        if self.scan_only:
            await self._single_scan()
        else:
            await self._run_loop()

    async def _single_scan(self):
        """Analyze all coins once and print signal summary."""
        log.info("\n📡 Analyzing all coins across all exchanges...\n")
        all_signals: list[IndicatorSignals] = []

        for coin in config.COINS:
            signals = await self.engine.analyze_coin(coin)
            all_signals.extend(signals)

        if not all_signals:
            log.info("No signal data available.")
        else:
            all_signals.sort(key=lambda s: abs(s.total_score), reverse=True)
            log.info(f"{'Coin':>6} {'Exchange':>14} {'Price':>12} {'Score':>8} "
                     f"{'RSI':>6} {'MACD':>6} {'Stoch':>6} {'EMA':>6} {'OBV':>6} {'VWAP':>6} "
                     f"{'ATR%':>6} {'Signal':>10}")
            log.info("-" * 110)

            for sig in all_signals:
                if sig.total_score >= config.BUY_THRESHOLD:
                    signal = f"{Fore.GREEN}BUY{Style.RESET_ALL}"
                elif sig.total_score <= config.SELL_THRESHOLD:
                    signal = f"{Fore.RED}SELL{Style.RESET_ALL}"
                elif not sig.volatility_ok:
                    signal = f"{Fore.YELLOW}NO TRADE{Style.RESET_ALL}"
                else:
                    signal = "WAIT"

                vol_marker = "✓" if sig.volatility_ok else "✗"

                log.info(
                    f"{sig.coin:>6} {sig.exchange:>14} ${sig.price:>11,.2f} "
                    f"{sig.total_score:>+8.2f} "
                    f"{sig.rsi:>6.1f} {sig.macd_score:>+6.1f} {sig.stoch_k:>6.1f} "
                    f"{sig.ema_score:>+6.1f} {sig.obv_score:>+6.1f} {sig.vwap_score:>+6.1f} "
                    f"{sig.atr_pct:>5.2f}{vol_marker} "
                    f"{signal:>10}"
                )

        await self.manager.close_all()

    async def _run_loop(self):
        """Main continuous loop."""
        scan_count = 0

        log.info(f"\n🚀 Starting continuous scan every {config.SCAN_INTERVAL}s... Press Ctrl+C to stop.\n")

        try:
            while True:
                scan_count += 1
                self.engine.scan_count = scan_count
                scan_signals: list[IndicatorSignals] = []

                for coin in config.COINS:
                    try:
                        signals = await self.engine.analyze_coin(coin)
                        scan_signals.extend(signals)

                        for sig in signals:
                            await self.engine.evaluate_and_trade(sig)

                    except Exception as e:
                        log.error(f"Error analyzing {coin}: {e}")

                # Push state to the live dashboard
                self._broadcast_state(scan_count, scan_signals)

                # Status update every 20 scans
                if scan_count % 20 == 0:
                    total_trades = len(self.engine.trade_log)
                    open_pos = len(self.engine.positions)
                    winners = sum(1 for t in self.engine.trade_log if t.profit_usd > 0)
                    log.info(
                        f"📊 Scan #{scan_count} | "
                        f"Open positions: {open_pos} | "
                        f"Trades: {total_trades} (W:{winners} L:{total_trades - winners}) | "
                        f"P&L: ${self.engine.cumulative_pnl:+.2f}"
                    )

                await asyncio.sleep(config.SCAN_INTERVAL)

        except KeyboardInterrupt:
            log.info("\n⏹ Bot stopped by user.")
        finally:
            self._print_summary()
            await self.dashboard.stop()
            await self.manager.close_all()

    def _broadcast_state(self, scan_count: int, scan_signals: list[IndicatorSignals]):
        """Build the full state dict and push it to all dashboard clients."""
        warmup_scans = getattr(config, "WARMUP_SCANS", 3)
        is_warmup = scan_count <= warmup_scans

        # Exchange connection status
        exchanges = []
        for name, conf in config.EXCHANGES.items():
            if not conf.get("enabled", True):
                continue
            ex_obj = self.manager.exchanges.get(name)
            ok = ex_obj is not None
            error = self.manager._connect_errors.get(name, "") if not ok else ""
            exchanges.append({"name": name, "ok": ok, "error": error})

        # Signals
        signals_data = []
        for sig in scan_signals:
            streak_key = f"{sig.coin}:{sig.exchange}"
            streak = self.engine._signal_streak.get(streak_key, 0)
            confirmation_needed = getattr(config, "CONFIRMATION_SCANS", 2)
            confirming = False
            if not is_warmup:
                if sig.total_score >= config.BUY_THRESHOLD and 0 < streak < confirmation_needed:
                    confirming = True
                elif sig.total_score <= config.SELL_THRESHOLD and 0 < abs(streak) < confirmation_needed:
                    confirming = True

            signals_data.append({
                "coin": sig.coin,
                "exchange": sig.exchange,
                "price": sig.price,
                "total_score": round(sig.total_score, 2),
                "rsi": round(sig.rsi, 1),
                "rsi_score": round(sig.rsi_score, 2),
                "macd_score": round(sig.macd_score, 2),
                "stoch_k": round(sig.stoch_k, 1),
                "stoch_d": round(sig.stoch_d, 1),
                "stoch_score": round(sig.stoch_score, 2),
                "ema_score": round(sig.ema_score, 2),
                "obv_score": round(sig.obv_score, 2),
                "obv_trend": sig.obv_trend,
                "vwap_score": round(sig.vwap_score, 2),
                "atr_pct": round(sig.atr_pct, 3),
                "volatility_ok": sig.volatility_ok,
                "trend_bullish": sig.trend_bullish,
                "trend_bearish": sig.trend_bearish,
                "warmup": is_warmup,
                "confirming": confirming,
            })

        # Positions with live P&L
        positions_data = []
        sig_by_coin = {}
        for sig in scan_signals:
            sig_by_coin[f"{sig.coin}:{sig.exchange}"] = sig

        for pos in self.engine.positions:
            key = f"{pos.coin}:{pos.exchange}"
            current_sig = sig_by_coin.get(key)
            current_price = current_sig.price if current_sig else pos.entry_price

            if pos.side == "long":
                pnl_pct = ((current_price - pos.entry_price) / pos.entry_price) * 100
            else:
                pnl_pct = ((pos.entry_price - current_price) / pos.entry_price) * 100
            pnl_usd = pos.amount_usd * (pnl_pct / 100)

            hold_secs = time.time() - pos.entry_time
            pos_data = {
                "coin": pos.coin,
                "exchange": pos.exchange,
                "side": pos.side,
                "entry_price": pos.entry_price,
                "current_price": current_price,
                "stop_loss": pos.stop_loss,
                "take_profit": pos.take_profit,
                "original_sl": pos.original_sl,
                "at_breakeven": pos.at_breakeven,
                "trailing_active": pos.trailing_active,
                "pnl_pct": round(pnl_pct, 3),
                "pnl_usd": round(pnl_usd, 2),
                "amount_usd": pos.amount_usd,
                "entry_time": pos.entry_time,
                "hold_seconds": round(hold_secs),
            }
            if current_sig:
                pos_data["indicators"] = {
                    "rsi": round(current_sig.rsi, 1),
                    "macd": round(current_sig.macd_score, 2),
                    "stoch_k": round(current_sig.stoch_k, 1),
                    "ema": round(current_sig.ema_score, 2),
                    "obv": current_sig.obv_trend,
                    "vwap": round(current_sig.vwap_score, 2),
                }
            positions_data.append(pos_data)

        # Completed trades
        trades_data = []
        for t in self.engine.trade_log:
            trades_data.append({
                "coin": t.coin,
                "exchange": t.exchange,
                "side": t.side,
                "entry_price": t.entry_price,
                "exit_price": t.exit_price,
                "profit_usd": round(t.profit_usd, 2),
                "profit_pct": round(t.profit_pct, 2),
                "reason": t.reason,
            })

        winners = sum(1 for t in self.engine.trade_log if t.profit_usd > 0)
        total_trades = len(self.engine.trade_log)

        # Score history (last 30 per coin:exchange)
        for sig in scan_signals:
            key = f"{sig.coin}:{sig.exchange}"
            if key not in self._score_history:
                self._score_history[key] = []
            self._score_history[key].append(round(sig.total_score, 2))
            if len(self._score_history[key]) > 30:
                self._score_history[key].pop(0)

        # P&L history (one point per scan)
        unrealized = sum(p.get("pnl_usd", 0) for p in positions_data)
        self._pnl_history.append({
            "scan": scan_count,
            "realized": round(self.engine.cumulative_pnl, 2),
            "total": round(self.engine.cumulative_pnl + unrealized, 2),
        })
        if len(self._pnl_history) > 500:
            self._pnl_history.pop(0)

        # Events: detect new trades and breakeven moves
        events = []
        current_trade_count = len(self.engine.trade_log)
        if current_trade_count > self._prev_trade_count:
            for t in self.engine.trade_log[self._prev_trade_count:]:
                etype = "win" if t.profit_usd > 0 else "loss"
                events.append({"type": etype, "coin": t.coin, "pnl": round(t.profit_usd, 2), "reason": t.reason})
            self._prev_trade_count = current_trade_count

        for pos in self.engine.positions:
            pos_key = f"{pos.coin}:{pos.exchange}"
            if pos.at_breakeven and pos_key not in self._prev_breakeven_set:
                events.append({"type": "breakeven", "coin": pos.coin})
                self._prev_breakeven_set.add(pos_key)

        # Check for new entries (positions opened this scan)
        for pos in self.engine.positions:
            if pos.entry_time > time.time() - config.SCAN_INTERVAL - 2:
                events.append({"type": "entry", "coin": pos.coin, "side": pos.side})

        # Remove stale breakeven keys for closed positions
        open_keys = {f"{p.coin}:{p.exchange}" for p in self.engine.positions}
        self._prev_breakeven_set &= open_keys

        # Session stats
        elapsed = time.time() - self._start_time
        trades_per_hour = (total_trades / (elapsed / 3600)) if elapsed > 0 else 0
        avg_hold = 0.0
        if self.engine.trade_log:
            avg_hold = sum(
                (t.exit_price and elapsed) for t in self.engine.trade_log
            ) / len(self.engine.trade_log)

        state = {
            "live": self.live,
            "exchanges": exchanges,
            "buy_threshold": config.BUY_THRESHOLD,
            "sell_threshold": config.SELL_THRESHOLD,
            "signals": signals_data,
            "positions": positions_data,
            "trades": trades_data,
            "score_history": self._score_history,
            "pnl_history": self._pnl_history,
            "log_lines": _dashboard_log_buffer[-30:],
            "events": events,
            "summary": {
                "scan": scan_count,
                "open_positions": len(self.engine.positions),
                "total_trades": total_trades,
                "wins": winners,
                "losses": total_trades - winners,
                "pnl": round(self.engine.cumulative_pnl, 2),
                "elapsed": round(elapsed),
                "trades_per_hour": round(trades_per_hour, 1),
                "start_time": self._start_time,
            },
        }

        self.dashboard.broadcast(state)

    async def _manual_close(self, coin: str, exchange: str):
        """Handle manual close request from the dashboard UI."""
        pos = next((p for p in self.engine.positions if p.coin == coin and p.exchange == exchange), None)
        if not pos:
            log.info(f"📊 Manual close: no open position for {coin} on {exchange}")
            return
        sig_key = f"{exchange}:{pos.symbol}"
        last_sig = self.engine._last_signals.get(sig_key)
        price = last_sig.price if last_sig else pos.entry_price
        log.info(f"📊 Manual close requested for {coin} on {exchange} @ ${price:,.2f}")
        await self.engine._close_position(pos, price, "manual-close")

    def _print_summary(self):
        trades = self.engine.trade_log
        positions = self.engine.positions

        log.info("\n" + "=" * 60)
        log.info("  SESSION SUMMARY")
        log.info("=" * 60)

        if positions:
            log.info(f"\n  Open positions: {len(positions)}")
            for pos in positions:
                log.info(f"    {pos.side.upper()} {pos.coin} on {pos.exchange} @ ${pos.entry_price:,.2f}")

        if not trades:
            log.info("  No completed trades this session.")
            log.info("=" * 60)
            return

        total_profit = sum(t.profit_usd for t in trades)
        winners = [t for t in trades if t.profit_usd > 0]
        losers = [t for t in trades if t.profit_usd <= 0]

        log.info(f"  Completed trades: {len(trades)}")
        log.info(f"  Winners: {len(winners)} | Losers: {len(losers)}")
        if trades:
            win_rate = len(winners) / len(trades) * 100
            log.info(f"  Win rate: {win_rate:.1f}%")
        log.info(f"  Total P&L: ${total_profit:+.2f}")
        if trades:
            avg = total_profit / len(trades)
            best = max(t.profit_usd for t in trades)
            worst = min(t.profit_usd for t in trades)
            log.info(f"  Avg profit/trade: ${avg:+.2f}")
            log.info(f"  Best trade: ${best:+.2f}")
            log.info(f"  Worst trade: ${worst:+.2f}")
        log.info("=" * 60)


# ── Entry Point ───────────────────────────────────────────────

async def main():
    dry_run = "--dry-run" in sys.argv
    scan_only = "--scan-only" in sys.argv

    bot = IndicatorBot(dry_run=dry_run, scan_only=scan_only)
    await bot.start()


if __name__ == "__main__":
    asyncio.run(main())
