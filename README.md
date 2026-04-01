# Predictor Crypto Bot

An indicator-based directional trading bot that uses 7 technical indicators (RSI, MACD, Stochastic, EMA, OBV, VWAP, ATR) to generate buy/sell signals across multiple crypto exchanges.

## Supported Exchanges

- Binance
- Kraken
- Coinbase Exchange
- Gemini
- Crypto.com

## Features

- Multi-exchange support via CCXT
- 7 configurable technical indicators with weighted scoring
- Confirmation-based signal filtering (requires consecutive agreeing scans)
- ATR-based dynamic stop-loss and take-profit
- Trailing stops with activation threshold
- Risk management (max positions, directional limits, cumulative loss cap, cooldowns)
- Live web dashboard for real-time monitoring
- Paper trading mode (default) with easy switch to live

## Setup

1. **Clone the repo and install dependencies:**

   ```bash
   git clone https://github.com/YOUR_USERNAME/Predictor-Crypto-Bot.git
   cd Predictor-Crypto-Bot
   python -m venv .venv
   source .venv/bin/activate
   pip install -r requirements.txt
   ```

2. **Configure your API keys:**

   ```bash
   cp .env.example .env
   ```

   Edit `.env` and add your exchange API keys.

3. **Adjust settings** in `indicator_config.py` (coins, timeframes, thresholds, risk limits).

4. **Run the bot:**

   ```bash
   python indicator_bot.py
   ```

5. **View the dashboard** at `http://localhost:8080`.

## Configuration

All settings are in `indicator_config.py`, including:

- Which exchanges to enable
- Coins to trade and quote currency
- Candle timeframe and scan interval
- Indicator parameters and weights
- Signal thresholds and confirmation requirements
- Risk management (position limits, stop-loss, trailing stops, fees)

## Disclaimer

This bot is for educational purposes. Cryptocurrency trading carries significant risk. Use at your own risk and never trade with money you can't afford to lose. Always start with `LIVE_TRADING = False` (paper mode) to validate signals before going live.
