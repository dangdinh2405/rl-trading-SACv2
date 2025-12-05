"""
Test enhanced environment with regime detection and triple barrier
"""
import os
import sys
current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)
if parent_dir not in sys.path:
    sys.path.insert(0, parent_dir)

from envs.stock_trading_env import StockTradingEnv
import numpy as np

print("="*60)
print("TESTING ENHANCED ENVIRONMENT")
print("="*60)

# Create environment
env = StockTradingEnv(data_split='train', symbol='CTG')

print(f"\n✓ Environment created")
print(f"  Observation space: {env.observation_space.shape}")
print(f"  Action space: {env.action_space.shape}")

# Reset environment
obs, info = env.reset()

print(f"\n✓ Environment reset")
print(f"  Observation shape: {obs.shape}")
print(f"  Initial balance: {info['balance']:,.0f} VND")
print(f"  Initial regime: {info['regime']} (confidence: {info['regime_confidence']:.2f})")

# Take some steps
print(f"\nTaking 10 random steps...")

for i in range(10):
    action = env.action_space.sample()
    obs, reward, done, truncated, info = env.step(action)
    
    if i < 5:
        print(f"\nStep {i+1}:")
        print(f"  Action: {action[0]:.3f}")
        print(f"  Regime: {info['regime']} ({info['regime_confidence']:.2f})")
        print(f"  Barrier status: {info['barrier_status']}")
        print(f"  Reward: {reward:.4f}")
        print(f"  Portfolio: {info['portfolio_value']:,.0f} VND")
    
    if done or truncated:
        break

print(f"\n{'='*60}")
print("✓ ENVIRONMENT WORKING!")
print(f"{'='*60}")

# Test regime detector directly
print(f"\nRegime detector configuration:")
configs = {
    'trending': env.regime_detector.get_regime_config('trending'),
    'sideways': env.regime_detector.get_regime_config('sideways'),
    'volatile': env.regime_detector.get_regime_config('volatile'),
    'low_volume': env.regime_detector.get_regime_config('low_volume')
}

for regime, config in configs.items():
    print(f"\n{regime.upper()}:")
    print(f"  Max position: {config['max_position'] * 100}%")
    print(f"  Min hold time: {config['min_hold_time']} steps")
    print(f"  Strategy: {config['trade_preference']}")

print(f"\n{'='*60}")
print("ALL TESTS PASSED! ✓")
print(f"{'='*60}")
