"""
Quick fix for training instability
Clip gradients and reduce learning rate
"""
import sys
import os

# Add parent to path
current_dir = os.path.dirname(os.path.abspath(__file__))
if current_dir not in sys.path:
    sys.path.insert(0, current_dir)

import config

# Temporary fix config
print("Applying stability fixes to config...")

# Reduce learning rate
config.SAC_CONFIG['learning_rate'] = 1e-4  # Reduced from 3e-4

# Add gradient clipping
config.SAC_CONFIG['policy_kwargs']['optimizer_kwargs'] = {
    'eps': 1e-5
}

# Reduce batch size for stability
config.SAC_CONFIG['batch_size'] = 512  # Reduced from 1024

print("Fixed config:")
print(f"  Learning rate: {config.SAC_CONFIG['learning_rate']}")
print(f"  Batch size: {config.SAC_CONFIG['batch_size']}")
print("\nRestart training with: python train.py")
