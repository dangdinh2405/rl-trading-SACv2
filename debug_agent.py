"""
Debug script to check if agent is actually trading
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

def check_agent_behavior(model_path='models/checkpoints/sac_trading_100000_steps.zip'):
    """Check what agent is doing"""
    
    print("="*60)
    print("AGENT BEHAVIOR ANALYSIS")
    print("="*60)
    
    # Load model
    try:
        model = SAC.load(model_path)
        print(f"✓ Loaded model: {model_path}\n")
    except:
        print(f"✗ Model not found: {model_path}")
        print("Training is still running or no checkpoint yet")
        return
    
    # Create test environment
    env = StockTradingEnv(data_split='val', symbol='MBB')
    
    # Run 3 episodes
    for ep in range(3):
        print(f"\n{'='*60}")
        print(f"Episode {ep+1}")
        print(f"{'='*60}")
        
        obs, info = env.reset()
        done = False
        step = 0
        
        actions_hist = []
        trades_count = {'buy': 0, 'sell': 0, 'hold': 0}
        
        while not done and step < 240:
            # Get action from agent
            action, _states = model.predict(obs, deterministic=True)
            action_value = float(action[0])
            actions_hist.append(action_value)
            
            # Categorize action
            if action_value > 0.01:
                trades_count['buy'] += 1
            elif action_value < -0.01:
                trades_count['sell'] += 1
            else:
                trades_count['hold'] += 1
            
            obs, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated
            step += 1
        
        # Print results
        print(f"\nSteps: {step}")
        print(f"Final Portfolio Value: {info['portfolio_value']:,.0f} VND")
        print(f"Return: {info['total_return']*100:.2f}%")
        print(f"\nAction Distribution:")
        print(f"  Buy:  {trades_count['buy']:3d} ({trades_count['buy']/step*100:5.1f}%)")
        print(f"  Hold: {trades_count['hold']:3d} ({trades_count['hold']/step*100:5.1f}%)")
        print(f"  Sell: {trades_count['sell']:3d} ({trades_count['sell']/step*100:5.1f}%)")
        
        print(f"\nAction Statistics:")
        print(f"  Mean:   {np.mean(actions_hist):7.4f}")
        print(f"  Std:    {np.std(actions_hist):7.4f}")
        print(f"  Min:    {np.min(actions_hist):7.4f}")
        print(f"  Max:    {np.max(actions_hist):7.4f}")
        
        print(f"\nTrades Executed: {len(env.trades)}")
        if len(env.trades) > 0:
            print("Sample trades:")
            for trade in env.trades[:5]:
                print(f"  {trade}")
        else:
            print("  ❌ NO TRADES AT ALL!")
    
    print(f"\n{'='*60}")
    print("DIAGNOSIS")
    print(f"{'='*60}")
    
    if trades_count['hold'] > step * 0.95:
        print("❌ PROBLEM: Agent is 95%+ HOLDING")
        print("   Agent learned to do NOTHING!")
        print("\n   Possible causes:")
        print("   1. Reward function not incentivizing trades")
        print("   2. Transaction costs too high")
        print("   3. Agent risk-averse (learned 'do nothing = safe')")
        print("\n   Solutions:")
        print("   - Add exploration bonus")
        print("   - Reduce transaction costs temporarily")
        print("   - Add reward shaping (small reward for trading)")
    else:
        print("✓ Agent IS trading!")
        print("  Training is working correctly")


if __name__ == '__main__':
    import glob
    
    # Find latest checkpoint
    checkpoints = glob.glob('models/checkpoints/*.zip')
    if checkpoints:
        latest = max(checkpoints, key=os.path.getctime)
        print(f"Checking latest checkpoint: {latest}\n")
        check_agent_behavior(latest)
    else:
        print("No checkpoints found yet. Train for at least 50k steps.")
