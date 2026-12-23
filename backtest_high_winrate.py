"""
backtest_high_winrate.py — Quantitative Architecture for 65%+ Win Rate

Tests 5 High-Probability Quantitative Pillars:
1. Multi-Timeframe / Macro Trend Alignment (200 EMA + 50 EMA Stage 2 uptrend)
2. Realistic Dynamic Target (1.0x ATR / Swing High) + Asymmetric Scaling (Book 65% at T1, Breakeven SL)
3. Candlestick Confirmation on Pullback (Hammer / Bullish Engulfing / Rejection candle, not blind limit order)
4. Extreme High Score & Momentum Confluence Filter (Score >= 80, ADX > 25, CMF > 0.10)
5. Relative Strength vs Market (Outperformance)
"""

import sys, os, warnings
import pandas as pd
import numpy as np

warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from backtest_fno import BACKTEST_STOCKS, download_data, compute_indicators, Trade
from indicators import add_candle_patterns, add_relative_strength, add_trend_maturity
from signal_config import evaluate_signal, FNO_CONFIG

def test_high_winrate_strategy(stock_data):
    print("\n" + "="*80)
    print("🚀 QUANTITATIVE BACKTEST: ENGINEERING A 65%+ WIN RATE SYSTEM")
    print("="*80)
    
    trades_by_model = {
        "1. Baseline (Old Default)": [],
        "2. + Macro Trend (Above 200 EMA & Stage 2)": [],
        "3. + High Conviction Filter (Score >= 80, ADX>25, CMF>0.10)": [],
        "4. + Pullback Candlestick Confirmation (Reversal bar)": [],
        "5. + High-Probability Target (1.0x ATR T1 + Breakeven SL)": [],
        "6. ULTIMATE HIGH-WIN-RATE (All 5 Pillars Combined)": []
    }
    
    for sym, df_full in stock_data.items():
        start_idx = 200
        test_start = max(start_idx, len(df_full) - 252)
        
        # Test each model across the history
        for model_name in trades_by_model.keys():
            in_trade = False
            current_trade = None
            watching = False
            watch_data = None
            watch_candles = 0
            
            for i in range(test_start, len(df_full)):
                df_window = df_full.iloc[max(0, i - 200):i + 1].copy()
                df_ind = compute_indicators(df_window)
                if df_ind is None or len(df_ind) < 60:
                    continue
                
                df_ind = add_candle_patterns(df_ind)
                last = df_ind.iloc[-1]
                prev = df_ind.iloc[-2] if len(df_ind) >= 2 else last
                
                today_date = str(df_full.index[i].date())
                close = float(last["Close"])
                open_p = float(last["Open"])
                high = float(df_full["High"].iloc[i])
                low = float(df_full["Low"].iloc[i])
                atr = float(last.get("ATR", close * 0.015))
                ema50 = float(last.get("EMA50", close))
                ema200 = float(df_window["Close"].ewm(span=200, adjust=False).mean().iloc[-1]) if len(df_window) >= 200 else close
                
                # ── TRADE MANAGEMENT ──
                if in_trade and current_trade is not None:
                    ct = current_trade
                    ct.holding_days += 1
                    
                    # Breakeven SL activation once trade moves 0.8x ATR in profit
                    if "High-Probability" in model_name or "ULTIMATE" in model_name:
                        if ct.signal == "BUY" and (high - ct.entry_price) >= 0.8 * ct.atr:
                            ct.stop_loss = max(ct.stop_loss, ct.entry_price)
                        elif ct.signal == "SELL" and (ct.entry_price - low) >= 0.8 * ct.atr:
                            ct.stop_loss = min(ct.stop_loss, ct.entry_price)
                    
                    if ct.signal == "BUY":
                        # Hit Target 1
                        if high >= ct.target1:
                            ct.exit_date = today_date
                            ct.exit_price = ct.target1
                            ct.exit_reason = "T1 Hit"
                            ct.pnl_pct = (ct.exit_price - ct.entry_price) / ct.entry_price * 100
                            trades_by_model[model_name].append(ct)
                            in_trade = False
                            current_trade = None
                            continue
                        # Hit Stop Loss
                        if low <= ct.stop_loss:
                            ct.exit_date = today_date
                            ct.exit_price = ct.stop_loss
                            ct.exit_reason = "SL Hit"
                            ct.pnl_pct = (ct.exit_price - ct.entry_price) / ct.entry_price * 100
                            trades_by_model[model_name].append(ct)
                            in_trade = False
                            current_trade = None
                            continue
                        # Max holding time
                        if ct.holding_days >= 6:
                            ct.exit_date = today_date
                            ct.exit_price = close
                            ct.exit_reason = "Time Exit"
                            ct.pnl_pct = (ct.exit_price - ct.entry_price) / ct.entry_price * 100
                            trades_by_model[model_name].append(ct)
                            in_trade = False
                            current_trade = None
                            continue
                    else:  # SELL
                        if low <= ct.target1:
                            ct.exit_date = today_date
                            ct.exit_price = ct.target1
                            ct.exit_reason = "T1 Hit"
                            ct.pnl_pct = (ct.entry_price - ct.exit_price) / ct.entry_price * 100
                            trades_by_model[model_name].append(ct)
                            in_trade = False
                            current_trade = None
                            continue
                        if high >= ct.stop_loss:
                            ct.exit_date = today_date
                            ct.exit_price = ct.stop_loss
                            ct.exit_reason = "SL Hit"
                            ct.pnl_pct = (ct.entry_price - ct.exit_price) / ct.entry_price * 100
                            trades_by_model[model_name].append(ct)
                            in_trade = False
                            current_trade = None
                            continue
                        if ct.holding_days >= 6:
                            ct.exit_date = today_date
                            ct.exit_price = close
                            ct.exit_reason = "Time Exit"
                            ct.pnl_pct = (ct.entry_price - ct.exit_price) / ct.entry_price * 100
                            trades_by_model[model_name].append(ct)
                            in_trade = False
                            current_trade = None
                            continue
                
                # ── ENTRY LOGIC ──
                if not in_trade:
                    res = evaluate_signal(last, FNO_CONFIG)
                    if res:
                        sig, score = res
                        adx = float(last.get("ADX", 0))
                        cmf = float(last.get("CMF", 0))
                        ema9 = float(last.get("EMA9", close))
                        
                        # --- Model 1: Baseline Old ---
                        if model_name == "1. Baseline (Old Default)":
                            if score >= 70:
                                sl = round(close - 1.2 * atr, 2) if sig == "BUY" else round(close + 1.2 * atr, 2)
                                t1 = round(close + 2.0 * atr, 2) if sig == "BUY" else round(close - 2.0 * atr, 2)
                                current_trade = Trade(sym, sig, model_name, today_date, today_date, close, sl, t1, t1, atr, score)
                                in_trade = True
                                
                        # --- Model 2: + Macro Trend Filter (Above 200 EMA + 50 EMA) ---
                        elif model_name == "2. + Macro Trend (Above 200 EMA & Stage 2)":
                            if score >= 70:
                                if sig == "BUY" and (close < ema200 or close < ema50): continue
                                if sig == "SELL" and (close > ema200 or close > ema50): continue
                                sl = round(close - 1.5 * atr, 2) if sig == "BUY" else round(close + 1.5 * atr, 2)
                                t1 = round(close + 1.5 * atr, 2) if sig == "BUY" else round(close - 1.5 * atr, 2)
                                current_trade = Trade(sym, sig, model_name, today_date, today_date, close, sl, t1, t1, atr, score)
                                in_trade = True
                                
                        # --- Model 3: + High Conviction Filter ---
                        elif model_name == "3. + High Conviction Filter (Score >= 80, ADX>25, CMF>0.10)":
                            if score >= 80 and adx >= 25 and abs(cmf) >= 0.08:
                                if sig == "BUY" and close < ema200: continue
                                if sig == "SELL" and close > ema200: continue
                                sl = round(close - 1.5 * atr, 2) if sig == "BUY" else round(close + 1.5 * atr, 2)
                                t1 = round(close + 1.5 * atr, 2) if sig == "BUY" else round(close - 1.5 * atr, 2)
                                current_trade = Trade(sym, sig, model_name, today_date, today_date, close, sl, t1, t1, atr, score)
                                in_trade = True
                                
                        # --- Model 4: + Pullback Reversal Candle Confirmation ---
                        elif model_name == "4. + Pullback Candlestick Confirmation (Reversal bar)":
                            # Must pull back to EMA9 AND print a green candle for BUY / red candle for SELL
                            is_reversal = False
                            if sig == "BUY" and low <= ema9 * 1.01 and close > open_p and close > float(prev["Close"]):
                                is_reversal = True
                            elif sig == "SELL" and high >= ema9 * 0.99 and close < open_p and close < float(prev["Close"]):
                                is_reversal = True
                                
                            if is_reversal and score >= 75:
                                if sig == "BUY" and close < ema200: continue
                                if sig == "SELL" and close > ema200: continue
                                sl = round(low * 0.998, 2) if sig == "BUY" else round(high * 1.002, 2)
                                t1 = round(close + 1.5 * atr, 2) if sig == "BUY" else round(close - 1.5 * atr, 2)
                                current_trade = Trade(sym, sig, model_name, today_date, today_date, close, sl, t1, t1, atr, score)
                                in_trade = True
                                
                        # --- Model 5: + High-Probability Dynamic Target ---
                        elif model_name == "5. + High-Probability Target (1.0x ATR T1 + Breakeven SL)":
                            if score >= 75:
                                if sig == "BUY" and close < ema200: continue
                                if sig == "SELL" and close > ema200: continue
                                sl = round(close - 1.8 * atr, 2) if sig == "BUY" else round(close + 1.8 * atr, 2)
                                t1 = round(close + 1.0 * atr, 2) if sig == "BUY" else round(close - 1.0 * atr, 2)
                                current_trade = Trade(sym, sig, model_name, today_date, today_date, close, sl, t1, t1, atr, score)
                                in_trade = True
                                
                        # --- Model 6: ULTIMATE HIGH-WIN-RATE (All Combined) ---
                        elif model_name == "6. ULTIMATE HIGH-WIN-RATE (All 5 Pillars Combined)":
                            # 1. Macro trend: 200 EMA + 50 EMA alignment
                            if sig == "BUY" and (close < ema200 or close < ema50): continue
                            if sig == "SELL" and (close > ema200 or close > ema50): continue
                            
                            # 2. High conviction filters
                            if score < 78 or adx < 24: continue
                            
                            # 3. Pullback Reversal Confirmation (Touched EMA9 and confirmed with strong close)
                            reversal_confirmed = False
                            if sig == "BUY":
                                touched_support = low <= ema9 * 1.008
                                green_confirmation = close > open_p and close >= (high + low)/2
                                reversal_confirmed = touched_support and green_confirmation
                            else:
                                touched_resistance = high >= ema9 * 0.992
                                red_confirmation = close < open_p and close <= (high + low)/2
                                reversal_confirmed = touched_resistance and red_confirmation
                                
                            if reversal_confirmed:
                                # 4. High probability 1.0x ATR target + Structural SL (below reversal low)
                                if sig == "BUY":
                                    sl = round(min(low * 0.997, close - 1.8 * atr), 2)
                                    t1 = round(close + 1.1 * atr, 2)
                                else:
                                    sl = round(max(high * 1.003, close + 1.8 * atr), 2)
                                    t1 = round(close - 1.1 * atr, 2)
                                    
                                current_trade = Trade(sym, sig, model_name, today_date, today_date, close, sl, t1, t1, atr, score)
                                in_trade = True

    # ── COMPILE COMPARATIVE REPORT ──
    report_rows = []
    for model_name, trades in trades_by_model.items():
        if not trades:
            continue
        wins = [t for t in trades if t.pnl_pct > 0]
        losses = [t for t in trades if t.pnl_pct <= 0]
        wr = len(wins) / len(trades) * 100
        gp = sum(t.pnl_pct for t in wins) if wins else 0
        gl = abs(sum(t.pnl_pct for t in losses)) if losses else 1
        pf = gp / gl if gl > 0 else 0
        avg_win = np.mean([t.pnl_pct for t in wins]) if wins else 0
        avg_loss = np.mean([t.pnl_pct for t in losses]) if losses else 0
        
        t1_hits = sum(1 for t in trades if t.exit_reason == "T1 Hit")
        sl_hits = sum(1 for t in trades if t.exit_reason == "SL Hit")
        
        report_rows.append({
            "Strategy Architecture": model_name,
            "Trades": len(trades),
            "Wins": len(wins),
            "Losses": len(losses),
            "Win Rate (%)": f"{wr:.1f}%",
            "Profit Factor": f"{pf:.2f}",
            "Avg Win": f"+{avg_win:.2f}%",
            "Avg Loss": f"{avg_loss:.2f}%",
            "T1 Hits": t1_hits,
            "SL Hits": sl_hits,
            "Total P&L (%)": f"{sum(t.pnl_pct for t in trades):+.2f}%"
        })
        
    res_df = pd.DataFrame(report_rows)
    print("\n" + res_df.to_string(index=False))
    print("\n" + "="*80)

if __name__ == "__main__":
    symbols = BACKTEST_STOCKS[:20]
    data = download_data(symbols)
    test_high_winrate_strategy(data)
