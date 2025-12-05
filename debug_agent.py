"""
Debug script with TARGET POSITION action interpretation
"""
import os
import sys
current_dir = os.path.dirname(os.path.abspath(__file__))
if current_dir not in sys.path:
    sys.path.insert(0, current_dir)

import numpy as np
from stable_baselines3 import SAC
from envs.stock_trading_env import StockTradingEnv
import config

def debug_single_episode(model, env, verbose=True):
    """Run one episode with detailed step-by-step output"""
    obs, info = env.reset()
    done = False
    step = 0
    trades_count = 0
    
    print(f"\n{'='*80}")
    print(f"Starting episode - Symbol: {info['symbol']}")
    print(f"{'='*80}\n")
    
    while not done and step < config.EPISODE_LENGTH:
        # Get action
        action, _states = model.predict(obs, deterministic=True)
        obs, reward, terminated, truncated, info = env.step(action)
        done = terminated or truncated
        
        if verbose and step % 100 == 0:  # Print every 100 steps
            # Interpret action with TARGET POSITION semantics
            action_value = action[0]
            target_equity_ratio = (action_value + 1.0) / 2.0
            target_equity_pct = target_equity_ratio * 100
            
            # Current position
            current_price = info['current_price']
            equity = info['portfolio_value']
            current_equity_value = info['total_shares'] * current_price
            current_equity_pct = (current_equity_value / equity * 100) if equity > 0 else 0
            
            print(f"\n{'='*80}")
            print(f"Step {step + 1}/{config.EPISODE_LENGTH}")
            print(f"{'='*80}")
            print(f"🎯 TARGET POSITION:")
            print(f"   Action: {action_value:+.3f} → Target {target_equity_pct:.1f}% equity / {100-target_equity_pct:.1f}% cash")
            print(f"   Current: {current_equity_pct:.1f}% equity / {100-current_equity_pct:.1f}% cash")
            
            delta = target_equity_pct - current_equity_pct
            if abs(delta) < 1:
                print(f"   Status: ✓ HOLDING (at target)")
            elif delta > 0:
                print(f"   Status: → BUYING (+{delta:.1f}% equity needed)")
            else:
                print(f"   Status: ← SELLING ({abs(delta):.1f}% equity reduction)")
            
            print(f"\n📊 PORTFOLIO:")
            print(f"   Price: {current_price:.2f} VND")
            print(f"   Balance: {info['balance']:,.0f} VND")
            print(f"   Shares: {info['total_shares']} (T+2: {info['t2_sellable']})")
            print(f"   Value: {equity:,.0f} VND")
            print(f"   Return: {info['total_return']*100:+.2f}%")
        step += 1
    
    print(f"\n{'='*80}")
    print(f"EPISODE COMPLETE")
    print(f"{'='*80}")
    print(f"Total Steps: {step}")
    print(f"Final Value: {info['portfolio_value']:,.0f} VND")
    print(f"Total Return: {info['total_return']*100:+.2f}%")
    print(f"Trades Executed: {trades_count}")
    print(f"Total Trade Records: {len(env.trades)}\n")
    
    return info['total_return']

def check_agent_behavior(model_path=None):
    """Check what agent is doing with target position actions"""
    
    print("="*80)
    print("AGENT BEHAVIOR ANALYSIS - TARGET POSITION MODE")
    print("="*80)
    
    # Auto-find latest checkpoint
    if model_path is None:
        import glob
        checkpoints = glob.glob('models/checkpoints/*.zip')
        if checkpoints:
            model_path = max(checkpoints, key=os.path.getctime)
            print(f"✓ Auto-detected: {model_path}\n")
        else:
            print("✗ No checkpoints found!")
            return
    
    # Load model
    try:
        model = SAC.load(model_path)
        print(f"✓ Loaded model\n")
    except Exception as e:
        print(f"✗ Failed: {e}")
        return
    
    # Create environment
    env = StockTradingEnv(data_split='val', symbol='MBB')
    
    # Run single detailed episode
    debug_single_episode(model, env, verbose=True)

if __name__ == '__main__':
    print("Searching for latest checkpoint...")
    check_agent_behavior()
