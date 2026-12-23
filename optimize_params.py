"""
optimize_params.py — Parameter Sensitivity & Optimization Grid for FNO Strategy

Tests variations in:
- Score thresholds (70, 75, 80, 85)
- Stop Loss multiplier (1.2, 1.5, 1.8, 2.0)
- Target 1 multiplier (1.2, 1.5, 1.8, 2.0, 2.5)
- Trend filter (with vs without 200 EMA trend alignment)
- Trailing SL levels
"""

import sys, os, warnings
import pandas as pd
import numpy as np

warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from backtest_fno import (
    BACKTEST_STOCKS, download_data, compute_indicators, 
    find_swing_low, find_swing_high, Trade, compute_stats
)
from signal_config import evaluate_signal, FNO_CONFIG

def run_parameter_sweep(stock_data):
    results = []
    
    # Test combinations
    score_thresholds = [70, 75, 80]
    sl_multipliers = [1.2, 1.5, 2.0]
    t1_multipliers = [1.2, 1.5, 2.0, 2.5]
    pullback_options = [False, True]
    ema200_filters = [False, True]
    
    total_combos = len(score_thresholds) * len(sl_multipliers) * len(t1_multipliers) * len(pullback_options) * len(ema200_filters)
    print(f"Testing {total_combos} parameter combinations across {len(stock_data)} stocks...\n")
    
    combo_count = 0
    for min_score in score_thresholds:
        for sl_mult in sl_multipliers:
            for t1_mult in t1_multipliers:
                for use_pullback in pullback_options:
                    for use_ema200 in ema200_filters:
                        combo_count += 1
                        all_trades = []
                        
                        for sym, df_full in stock_data.items():
                            start_idx = 200
                            test_start = max(start_idx, len(df_full) - 252)
                            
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
                                
                                last = df_ind.iloc[-1]
                                today_date = str(df_full.index[i].date())
                                close = float(last["Close"])
                                high = float(df_full["High"].iloc[i])
                                low = float(df_full["Low"].iloc[i])
                                ema200 = float(df_window["Close"].ewm(span=200, adjust=False).mean().iloc[-1]) if len(df_window) >= 200 else close
                                
                                # Trade management
                                if in_trade and current_trade is not None:
                                    ct = current_trade
                                    ct.holding_days += 1
                                    
                                    # Trailing SL (Breakeven at 1.0x ATR)
                                    if ct.atr > 0:
                                        if ct.signal == "BUY" and (close - ct.entry_price) >= 1.0 * ct.atr:
                                            ct.stop_loss = max(ct.stop_loss, ct.entry_price)
                                        elif ct.signal == "SELL" and (ct.entry_price - close) >= 1.0 * ct.atr:
                                            ct.stop_loss = min(ct.stop_loss, ct.entry_price)
                                    
                                    if ct.signal == "BUY":
                                        if low <= ct.stop_loss:
                                            ct.exit_date = today_date
                                            ct.exit_price = ct.stop_loss
                                            ct.exit_reason = "SL Hit"
                                            ct.pnl_pct = (ct.exit_price - ct.entry_price) / ct.entry_price * 100
                                            all_trades.append(ct)
                                            in_trade = False
                                            current_trade = None
                                            continue
                                        if high >= ct.target1:
                                            ct.exit_date = today_date
                                            ct.exit_price = ct.target1
                                            ct.exit_reason = "T1 Hit"
                                            ct.pnl_pct = (ct.exit_price - ct.entry_price) / ct.entry_price * 100
                                            all_trades.append(ct)
                                            in_trade = False
                                            current_trade = None
                                            continue
                                        if ct.holding_days >= 8:
                                            ct.exit_date = today_date
                                            ct.exit_price = close
                                            ct.exit_reason = "Time Exit"
                                            ct.pnl_pct = (ct.exit_price - ct.entry_price) / ct.entry_price * 100
                                            all_trades.append(ct)
                                            in_trade = False
                                            current_trade = None
                                            continue
                                    else:
                                        if high >= ct.stop_loss:
                                            ct.exit_date = today_date
                                            ct.exit_price = ct.stop_loss
                                            ct.exit_reason = "SL Hit"
                                            ct.pnl_pct = (ct.entry_price - ct.exit_price) / ct.entry_price * 100
                                            all_trades.append(ct)
                                            in_trade = False
                                            current_trade = None
                                            continue
                                        if low <= ct.target1:
                                            ct.exit_date = today_date
                                            ct.exit_price = ct.target1
                                            ct.exit_reason = "T1 Hit"
                                            ct.pnl_pct = (ct.entry_price - ct.exit_price) / ct.entry_price * 100
                                            all_trades.append(ct)
                                            in_trade = False
                                            current_trade = None
                                            continue
                                        if ct.holding_days >= 8:
                                            ct.exit_date = today_date
                                            ct.exit_price = close
                                            ct.exit_reason = "Time Exit"
                                            ct.pnl_pct = (ct.entry_price - ct.exit_price) / ct.entry_price * 100
                                            all_trades.append(ct)
                                            in_trade = False
                                            current_trade = None
                                            continue
                                
                                # Pullback logic
                                if use_pullback:
                                    if watching and watch_data and not in_trade:
                                        watch_candles += 1
                                        ema9 = float(last.get("EMA9", close))
                                        st_dir = last.get("ST_Direction")
                                        
                                        if (watch_data["signal"] == "BUY" and st_dir == -1) or (watch_data["signal"] == "SELL" and st_dir == 1) or watch_candles > 5:
                                            watching = False
                                            watch_data = None
                                        elif (watch_data["signal"] == "BUY" and close <= ema9 * 1.005) or (watch_data["signal"] == "SELL" and close >= ema9 * 0.995):
                                            sig = watch_data["signal"]
                                            entry = close
                                            atr = float(last["ATR"])
                                            sl = round(entry - sl_mult * atr, 2) if sig == "BUY" else round(entry + sl_mult * atr, 2)
                                            t1 = round(entry + t1_mult * atr, 2) if sig == "BUY" else round(entry - t1_mult * atr, 2)
                                            
                                            current_trade = Trade(
                                                symbol=sym, signal=sig, strategy="PB", signal_date=watch_data["date"],
                                                entry_date=today_date, entry_price=entry, stop_loss=sl, target1=t1, target2=t1, atr=atr, score=watch_data["score"]
                                            )
                                            in_trade = True
                                            watching = False
                                            watch_data = None
                                    
                                    if not in_trade and not watching:
                                        res = evaluate_signal(last, FNO_CONFIG)
                                        if res and res[1] >= min_score:
                                            sig, score = res
                                            # EMA200 Macro Trend filter
                                            if use_ema200:
                                                if sig == "BUY" and close < ema200: continue
                                                if sig == "SELL" and close > ema200: continue
                                            watching = True
                                            watch_candles = 0
                                            watch_data = {"signal": sig, "score": score, "date": today_date}
                                else:
                                    # Immediate entry
                                    if not in_trade:
                                        res = evaluate_signal(last, FNO_CONFIG)
                                        if res and res[1] >= min_score:
                                            sig, score = res
                                            if use_ema200:
                                                if sig == "BUY" and close < ema200: continue
                                                if sig == "SELL" and close > ema200: continue
                                            atr = float(last["ATR"])
                                            sl = round(close - sl_mult * atr, 2) if sig == "BUY" else round(close + sl_mult * atr, 2)
                                            t1 = round(close + t1_mult * atr, 2) if sig == "BUY" else round(close - t1_mult * atr, 2)
                                            current_trade = Trade(
                                                symbol=sym, signal=sig, strategy="IMM", signal_date=today_date,
                                                entry_date=today_date, entry_price=close, stop_loss=sl, target1=t1, target2=t1, atr=atr, score=score
                                            )
                                            in_trade = True
                        
                        if all_trades:
                            wins = [t for t in all_trades if t.pnl_pct > 0]
                            losses = [t for t in all_trades if t.pnl_pct <= 0]
                            gp = sum(t.pnl_pct for t in wins) if wins else 0
                            gl = abs(sum(t.pnl_pct for t in losses)) if losses else 1
                            pf = round(gp / gl, 2) if gl > 0 else 0
                            wr = round(len(wins) / len(all_trades) * 100, 1)
                            tot_pnl = round(sum(t.pnl_pct for t in all_trades), 2)
                            
                            results.append({
                                "Score": min_score,
                                "Pullback": "Yes" if use_pullback else "No",
                                "EMA200": "Yes" if use_ema200 else "No",
                                "SL_ATR": sl_mult,
                                "T1_ATR": t1_mult,
                                "Trades": len(all_trades),
                                "Wins": len(wins),
                                "Win_Rate": wr,
                                "Total_PnL": tot_pnl,
                                "Profit_Factor": pf,
                                "Avg_PnL": round(np.mean([t.pnl_pct for t in all_trades]), 2),
                            })

    res_df = pd.DataFrame(results)
    if not res_df.empty:
        # Sort by Profit Factor and Total PnL
        top_pf = res_df.sort_values(by=["Profit_Factor", "Total_PnL"], ascending=False).head(15)
        print("=" * 90)
        print("🏆 TOP 15 PARAMETER CONFIGURATIONS (by Profit Factor & Expectancy)")
        print("=" * 90)
        print(top_pf.to_string(index=False))
        
        top_wr = res_df.sort_values(by=["Win_Rate", "Profit_Factor"], ascending=False).head(10)
        print("\n" + "=" * 90)
        print("🎯 TOP 10 CONFIGURATIONS (by Win Rate %)")
        print("=" * 90)
        print(top_wr.to_string(index=False))
        
        res_df.to_csv("data/output/optimization_sweep.csv", index=False)
        print("\nFull optimization grid saved to data/output/optimization_sweep.csv")

if __name__ == "__main__":
    symbols = BACKTEST_STOCKS[:20]
    data = download_data(symbols)
    run_parameter_sweep(data)
