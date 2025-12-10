"""
Debug T+2 Settlement Logic
Trace exactly how shares move through T0 → T1 → T2
"""
import os
import sys
current_dir = os.path.dirname(os.path.abspath(__file__))
if current_dir not in sys.path:
    sys.path.insert(0, current_dir)

import numpy as np
from envs.stock_trading_env import StockTradingEnv
import config

def debug_t2_settlement():
    """Manually trace T+2 settlement to find the bug"""
    
    print("=" * 80)
    print("DEBUG T+2 SETTLEMENT")
    print("=" * 80)
    print(f"MINUTES_PER_DAY = {config.MINUTES_PER_DAY}")
    print(f"EPISODE_LENGTH = {config.EPISODE_LENGTH}")
    print(f"USE_T_PLUS = {config.USE_T_PLUS}")
    print()
    
    env = StockTradingEnv(data_split='val', symbol='VCB')
    obs, info = env.reset()
    
    print(f"Symbol: {info['symbol']}")
    print(f"Initial balance: {info['balance']:,.0f}")
    print()
    
    # Force a BUY on step 0
    print("=" * 80)
    print("STEP 0: Forcing BUY (action=+1)")
    print("=" * 80)
    
    action = np.array([1.0])  # Full buy
    obs, reward, term, trunc, info = env.step(action)
    
    print(f"After buy:")
    print(f"  total_shares: {env.total_shares}")
    print(f"  t0_shares: {dict(env.t0_shares)}")
    print(f"  t1_shares: {dict(env.t1_shares)}")
    print(f"  t2_shares: {env.t2_shares}")
    print(f"  current_date_idx: {env.current_date_idx}")
    print()
    
    # Now simulate multiple days to see settlement
    days_to_simulate = 5
    
    for day in range(days_to_simulate):
        print("=" * 80)
        print(f"DAY {day + 1}: Running {config.MINUTES_PER_DAY} steps")
        print("=" * 80)
        
        for minute in range(config.MINUTES_PER_DAY):
            step = (day * config.MINUTES_PER_DAY) + minute + 1  # +1 because step 0 was buy
            
            if step >= config.EPISODE_LENGTH:
                print("Episode ended!")
                break
            
            # Try to SELL
            action = np.array([-1.0])  # Full sell
            obs, reward, term, trunc, info = env.step(action)
            
            # Print at end of each day
            if (step + 1) % config.MINUTES_PER_DAY == 0:
                print(f"\nEnd of Day {day + 1} (step {step + 1}):")
                print(f"  total_shares: {env.total_shares}")
                print(f"  t0_shares: {dict(env.t0_shares)}")
                print(f"  t1_shares: {dict(env.t1_shares)}")
                print(f"  t2_shares: {env.t2_shares}")
                print(f"  current_date_idx: {env.current_date_idx}")
                print(f"  balance: {env.balance:,.0f}")
                
                if env.t2_shares > 0:
                    print(f"  ✅ CAN SELL! t2_shares = {env.t2_shares}")
                else:
                    print(f"  ❌ Cannot sell yet. Waiting for T+2 settlement.")
                print()
        
        if term or trunc:
            break
    
    print("\n" + "=" * 80)
    print("TRADE HISTORY:")
    print("=" * 80)
    for trade in env.trades:
        print(f"  Step {trade['step']}: {trade['action'].upper()} {trade['shares']} @ {trade['price']:.2f}")

if __name__ == '__main__':
    debug_t2_settlement()
