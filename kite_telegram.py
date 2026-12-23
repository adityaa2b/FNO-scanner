"""
kite_telegram.py — Real-Time Telegram Alerts for the Live Zerodha Scanner

Sends instant Telegram notifications when the live scanner detects a signal.
Includes cooldown to avoid spamming the same stock repeatedly.

Usage:
    from kite_telegram import TelegramAlerter
    alerter = TelegramAlerter()
    alerter.send_signal_alert(signal_dict)
"""

import time
import logging
import requests
from datetime import datetime

from live_config import TELEGRAM_BOT_TOKEN, TELEGRAM_CHAT_ID, ALERT_COOLDOWN_MINUTES, REVERSAL_ALERT_BYPASS_COOLDOWN

logger = logging.getLogger(__name__)


class TelegramAlerter:
    """Manages Telegram notifications for live scanner signals."""

    def __init__(self):
        self.bot_token = TELEGRAM_BOT_TOKEN
        self.chat_id = TELEGRAM_CHAT_ID
        self._enabled = bool(self.bot_token and self.chat_id)

        # Cooldown tracking: {symbol: last_alert_timestamp}
        self._cooldowns = {}

        if not self._enabled:
            logger.warning("Telegram credentials not set. Alerts disabled.")

    def _is_on_cooldown(self, symbol: str) -> bool:
        """Check if a symbol is still on alert cooldown."""
        last_alert = self._cooldowns.get(symbol)
        if last_alert is None:
            return False
        elapsed_minutes = (time.time() - last_alert) / 60
        return elapsed_minutes < ALERT_COOLDOWN_MINUTES

    def _set_cooldown(self, symbol: str):
        """Mark a symbol as recently alerted."""
        self._cooldowns[symbol] = time.time()

    def _send_message(self, text: str, silent: bool = False) -> bool:
        """Send a message via Telegram Bot API."""
        if not self._enabled:
            print(f"[TELEGRAM DISABLED] {text[:100]}...")
            return False

        url = f"https://api.telegram.org/bot{self.bot_token}/sendMessage"
        payload = {
            "chat_id": self.chat_id,
            "text": text,
            "parse_mode": "HTML",
            "disable_notification": silent,
        }

        try:
            resp = requests.post(url, json=payload, timeout=10)
            if resp.status_code == 200:
                return True
            else:
                logger.error(f"Telegram API error: {resp.status_code} — {resp.text}")
                return False
        except Exception as e:
            logger.error(f"Telegram send failed: {e}")
            return False

    # =================== SIGNAL ALERTS ===================

    def send_signal_alert(self, signal: dict) -> bool:
        """
        Send a formatted signal alert to Telegram.

        Args:
            signal: Dict with keys: Stock, Signal, Score, CMP, Entry,
                    StopLoss, Target1, Target2, RiskReward, SuggestedQty,
                    CMF, MFI, DI_Signal, etc.

        Returns:
            True if sent, False if skipped (cooldown) or failed.
        """
        symbol = signal.get("Stock", "UNKNOWN")

        # Check cooldown
        if self._is_on_cooldown(symbol):
            logger.debug(f"Skipping alert for {symbol} — still on cooldown")
            return False

        # Format the message
        direction = signal.get("Signal", "BUY")
        emoji = "🟢" if direction == "BUY" else "🔴"
        score = signal.get("Score", 0)
        scanner = signal.get("Scanner", "F&O")
        scanner_label = "F&amp;O INTRADAY (65%+ Win Rate Plan)" if scanner == "F&O" else "SHORT SWING"
        oi_label = signal.get("OI_Interpretation", "N/A")
        oi_line = f"\n├ OI: {oi_label}" if oi_label != "N/A" else ""

        # Pullback entry info
        entry_type = signal.get("EntryType", "DIRECT")
        pullback_info = ""
        if entry_type == "PULLBACK":
            pb_level = signal.get("PullbackLevel", "N/A")
            candles_waited = signal.get("CandlesWaited", 0)
            pullback_info = f"\n\n✅ <b>PULLBACK ENTRY</b> — {pb_level} after {candles_waited} candles"

        macro_trend = signal.get("MacroTrend", "Aligned")
        nifty_regime = signal.get("NiftyRegime", "Aligned")
        t1_qty = signal.get("T1_Qty", signal.get("SuggestedQty", 0))
        t2_qty = signal.get("T2_Qty", 0)
        suggested_opt = signal.get("SuggestedOption", "N/A")
        
        opt_display = f"<b>{symbol} {suggested_opt}</b>" if suggested_opt != "N/A" else "<b>N/A (Check ATM Strike)</b>"

        msg = f"""⚡ <b>LIVE {scanner_label}</b> ⚡

{emoji} <b>{symbol}</b> — <b>{direction}</b>
━━━━━━━━━━━━━━━━━━━━━{pullback_info}

💡 <b>OPTION TO BUY:</b>
👉 {opt_display}

📊 <b>Score:</b> {score}/100
💰 <b>Stock CMP:</b> ₹{signal.get('CMP', 0):,.2f}
🎯 <b>Stock Entry:</b> ₹{signal.get('Entry', 0):,.2f}

🏛️ <b>Macro Trend:</b> {macro_trend}
📈 <b>Nifty 50:</b> {nifty_regime}

📋 <b>2-LEG EXECUTION PLAN:</b>
🎯 <b>Target 1 (Book 65%):</b> ₹{signal.get('Target1', 0):,.2f} [Qty: {t1_qty}]
🎯 <b>Target 2 (Runner 35%):</b> ₹{signal.get('Target2', 0):,.2f} [Qty: {t2_qty}]
🛡️ <b>Initial SL:</b> ₹{signal.get('StopLoss', 0):,.2f} <i>(Auto-shift to Cost @ T1)</i>

⚖️ <b>R:R:</b> 1:{signal.get('RiskReward', 0)} | <b>Total Qty:</b> {signal.get('SuggestedQty', 0)}
💵 <b>Risk/Trade:</b> ₹{signal.get('RiskPerTrade', 0):,.0f}

🕐 {datetime.now().strftime('%H:%M:%S IST')}
<i>Multi-Timeframe + Nifty Regime + 2-Leg Scaling</i>"""

        success = self._send_message(msg)
        if success:
            self._set_cooldown(symbol)
            logger.info(f"📱 Alert sent for {symbol} ({direction}) | Option: {symbol} {suggested_opt}")

        return success

    def send_exit_alert(self, signal: dict, reason: str) -> bool:
        """Exit alerts are disabled per user preference."""
        return False

    def send_reverse_alert(self, old_signal: dict, new_signal: dict, reason: str) -> bool:
        """Reverse alerts are disabled per user preference."""
        return False

    def send_iv_crush_warning(self, symbol: str, iv_drop_pct: float, signal: dict) -> bool:
        """IV crush warnings are disabled per user preference."""
        return False
            
        direction = signal.get("Signal", "BUY")
        entry_iv = signal.get("Entry_IV", 0)
        current_iv = signal.get("IV", 0)
        
        msg = f"""⚠️ <b>IV CRUSH WARNING — {symbol}</b>

📉 IV dropped by <b>{iv_drop_pct:.0f}%</b>
├ Your {direction} option may lose value
├ even if the stock moves in your favor.
└ Entry IV: {entry_iv:.0f}% → Current IV: {current_iv:.0f}%

💡 Consider closing if option premium has eroded.
🕐 {datetime.now().strftime('%H:%M:%S IST')}"""

        success = self._send_message(msg)
        if success:
            self._set_cooldown(cooldown_key)
            logger.info(f"⚠️ IV crush warning sent for {symbol}")
        return success

    # =================== STATUS ALERTS ===================

    def send_startup_alert(self, num_symbols: int):
        """Notify that the live scanner has started."""
        msg = f"""🚀 <b>Live Scanner STARTED</b>

📊 Monitoring <b>{num_symbols}</b> stocks
🕐 Started at {datetime.now().strftime('%H:%M:%S IST')}
⏱ Candle interval: 5 minutes
🔍 Strategies:
  ├ F&amp;O Intraday (10-Factor)
  └ Short Swing (8-Factor)

<i>Alerts will be sent when confluence is met.</i>"""

        self._send_message(msg, silent=True)

    def send_shutdown_alert(self, total_signals: int):
        """Notify that the live scanner has stopped."""
        msg = f"""🔴 <b>Live Scanner STOPPED</b>

📊 Total signals today: <b>{total_signals}</b>
🕐 Stopped at {datetime.now().strftime('%H:%M:%S IST')}

<i>Scanner will resume on the next trading day.</i>"""

        self._send_message(msg, silent=True)

    def send_error_alert(self, error: str):
        """Notify about a critical error."""
        msg = f"""⚠️ <b>Live Scanner ERROR</b>

{error}

🕐 {datetime.now().strftime('%H:%M:%S IST')}"""

        self._send_message(msg)
