"""
Training Script for SAC v2 Agent
Trains a single agent on all 10 stocks using symbol embedding
"""
import os
import argparse
from stable_baselines3 import SAC
from stable_baselines3.common.callbacks import EvalCallback, CheckpointCallback
from stable_baselines3.common.vec_env import DummyVecEnv
from stable_baselines3.common.monitor import Monitor  # ← ADD THIS
from stable_baselines3.common.env_checker import check_env
import torch

import config
from envs.stock_trading_env import StockTradingEnv


def make_env(data_split='train', monitor=True):
    """Create environment with optional Monitor wrapper"""
    def _init():
        env = StockTradingEnv(data_split=data_split)
        if monitor:
            # Wrap with Monitor for episode tracking
            log_dir = os.path.join(config.LOG_DIR, data_split)
            os.makedirs(log_dir, exist_ok=True)
            env = Monitor(env, log_dir)
        return env
    return _init


def train(args):
    """Main training function"""
    print("="*50)
    print("SAC v2 RL Trading System - Training")
    print("="*50)
    
    # Create directories
    os.makedirs(config.CHECKPOINT_DIR, exist_ok=True)
    os.makedirs(config.LOG_DIR, exist_ok=True)
    
    # Create training environment with Monitor
    print("\n1. Creating training environment...")
    train_env = DummyVecEnv([make_env('train', monitor=True)])
    print(f"   ✓ Training environment created with Monitor wrapper")
    
    # Create evaluation environment with Monitor
    print("\n2. Creating evaluation environment...")
    eval_env = DummyVecEnv([make_env('val', monitor=True)])
    print(f"   ✓ Evaluation environment created with Monitor wrapper")
    
    # Check environment
    if args.check_env:
        print("\n3. Checking environment...")
        check_env(StockTradingEnv(data_split='train'), warn=True)
        print("   ✓ Environment check passed")
    
    # Create SAC agent
    print("\n4. Creating SAC agent...")
    
    # GPU Configuration
    cuda_available = torch.cuda.is_available()
    device = 'cuda' if cuda_available and not args.cpu_only else 'cpu'
    
    print(f"\n   🖥️  Device Configuration:")
    print(f"   - CUDA Available: {cuda_available}")
    
    if cuda_available:
        gpu_name = torch.cuda.get_device_name(0)
        gpu_memory = torch.cuda.get_device_properties(0).total_memory / 1e9
        print(f"   - GPU: {gpu_name}")
        print(f"   - GPU Memory: {gpu_memory:.2f} GB")
        print(f"   - Using device: {device.upper()}")
        
        if 'RTX 4070' in gpu_name or '4070' in gpu_name:
            print(f"   ✅ RTX 4070 detected - Training will use GPU acceleration!")
        else:
            print(f"   ✅ GPU will be used for training")
    else:
        print(f"   - Using device: CPU (GPU not available)")
        print(f"   ⚠️  Training will be slower on CPU")
    
    
    # 4. Create or load SAC model
    print("\n4. Creating SAC agent...")
    
    if args.load:
        # Load from checkpoint for curriculum continuation
        print(f"   Loading checkpoint: {args.load}")
        try:
            model = SAC.load(
                args.load,
                env=train_env,
                device=device,
                verbose=1
            )
            print(f"   ✓ Checkpoint loaded - continuing from previous stage")
        except Exception as e:
            print(f"   ✗ Failed to load: {e}")
            print(f"   Creating new model instead...")
            args.load = None
    
    if not args.load:
        # Create new model
        model = SAC(
            policy="MlpPolicy",
            env=train_env,
            learning_rate=config.SAC_CONFIG['learning_rate'],
            buffer_size=config.SAC_CONFIG['buffer_size'],
            batch_size=config.SAC_CONFIG['batch_size'],
            tau=config.SAC_CONFIG['tau'],
            gamma=config.SAC_CONFIG['gamma'],
            train_freq=config.SAC_CONFIG['train_freq'],
            gradient_steps=config.SAC_CONFIG['gradient_steps'],
            ent_coef=config.SAC_CONFIG['ent_coef'],
            target_entropy=config.SAC_CONFIG['target_entropy'],
            policy_kwargs=config.SAC_CONFIG['policy_kwargs'],
            tensorboard_log=config.LOG_DIR,
            device=device,
            verbose=1
        )
    
    print(f"   ✓ SAC agent created")
    print(f"   - Policy: MlpPolicy")
    print(f"   - Learning rate: {config.SAC_CONFIG['learning_rate']}")
    print(f"   - Buffer size: {config.SAC_CONFIG['buffer_size']:,}")
    print(f"   - Batch size: {config.SAC_CONFIG['batch_size']}")
    
    # Setup callbacks
    print("\n5. Setting up callbacks...")
    
    # Evaluation callback
    eval_callback = EvalCallback(
        eval_env,
        best_model_save_path=config.CHECKPOINT_DIR,
        log_path=config.LOG_DIR,
        eval_freq=config.EVAL_FREQ,
        n_eval_episodes=config.N_EVAL_EPISODES,
        deterministic=True,
        render=False,
        verbose=1
    )
    
    # Checkpoint callback
    checkpoint_callback = CheckpointCallback(
        save_freq=config.CHECKPOINT_FREQ,
        save_path=config.CHECKPOINT_DIR,
        name_prefix='sac_trading',
        save_replay_buffer=True,
        save_vecnormalize=True,
    )
    
    callbacks = [eval_callback, checkpoint_callback]
    print(f"   ✓ Callbacks configured")
    print(f"   - Eval frequency: every {config.EVAL_FREQ:,} steps")
    print(f"   - Checkpoint frequency: every {config.CHECKPOINT_FREQ:,} steps")
    
    # Train
    print("\n6. Starting training...")
    print(f"   Total timesteps: {args.total_timesteps:,}")
    print(f"   Log directory: {config.LOG_DIR}")
    print(f"   Checkpoint directory: {config.CHECKPOINT_DIR}")
    print("\n" + "="*50)
    
    model.learn(
        total_timesteps=args.total_timesteps,
        callback=callbacks,
        log_interval=10,
        progress_bar=True
    )
    
    # Save final model
    final_model_path = os.path.join(config.MODEL_DIR, 'sac_final.zip')
    model.save(final_model_path)
    
    print("\n" + "="*50)
    print("Training completed!")
    print(f"Final model saved to: {final_model_path}")
    print(f"Best model saved to: {config.CHECKPOINT_DIR}/best_model.zip")
    print(f"\nTo monitor training:")
    print(f"  tensorboard --logdir={config.LOG_DIR}")
    print("="*50)
    
    return model


def main():
    parser = argparse.ArgumentParser(description='Train SAC agent for stock trading')
    parser.add_argument('--total-timesteps', type=int, default=config.TOTAL_TIMESTEPS,
                       help=f'Total training timesteps (default: {config.TOTAL_TIMESTEPS:,})')
    parser.add_argument('--check-env', action='store_true',
                       help='Check environment before training')
    parser.add_argument('--cpu-only', action='store_true',
                       help='Force CPU usage (GPU used by default if available)')
    parser.add_argument('--load', type=str, default=None,
                       help='Load checkpoint to continue training (for curriculum learning)')
    parser.add_argument('--test-mode', action='store_true',
                       help='Quick test run with 10k steps')
    
    args = parser.parse_args()
    
    # Test mode: quick run
    if args.test_mode:
        print("\n⚠️  TEST MODE: Running with 10,000 timesteps")
        args.total_timesteps = 10_000
        args.check_env = True
    
    # Train
    train(args)


if __name__ == '__main__':
    main()
