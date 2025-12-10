"""
Training Script for SAC v2 Agent
Trains a single agent on all 10 stocks using symbol embedding
"""
import os
import argparse
from stable_baselines3 import SAC
from stable_baselines3.common.callbacks import EvalCallback, CheckpointCallback
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv, VecNormalize
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.env_checker import check_env
import torch

import config
from envs.stock_trading_env import StockTradingEnv


# Number of parallel environments for training
N_ENVS = 10  # Adjust based on CPU cores (recommended: 4-8)


def make_env(data_split='train', symbol=None, monitor=True, env_id=0):
    """Create environment with optional Monitor wrapper
    
    Args:
        data_split: 'train', 'val', or 'test'
        symbol: Stock symbol (e.g., 'VCB'). If None, random symbol each episode
        monitor: Whether to wrap with Monitor for episode tracking
        env_id: Environment ID for unique log files in SubprocVecEnv
    """
    def _init():
        env = StockTradingEnv(data_split=data_split, symbol=symbol)
        if monitor:
            # Wrap with Monitor for episode tracking (unique filename per env)
            log_dir = os.path.join(config.LOG_DIR, data_split)
            os.makedirs(log_dir, exist_ok=True)
            env = Monitor(env, os.path.join(log_dir, f'env_{env_id}'))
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
    
    # Determine symbol mode
    symbol = None if args.symbol.lower() == 'all' else args.symbol.upper()
    symbol_info = 'ALL (multi-stock)' if symbol is None else symbol
    
    # Create training environment with SubprocVecEnv + VecNormalize
    n_envs = args.n_envs if hasattr(args, 'n_envs') else N_ENVS
    print(f"\n1. Creating {n_envs} parallel training environments for {symbol_info}...")
    
    # Use SubprocVecEnv for parallel environments (better CPU utilization)
    train_env = SubprocVecEnv(
        [make_env('train', symbol=symbol, monitor=True, env_id=i) for i in range(n_envs)],
        start_method='spawn'  # 'spawn' is safer on Windows
    )
    train_env = VecNormalize(
        train_env,
        norm_obs=True,       # Normalize observations using running mean/std
        norm_reward=True,    # Normalize rewards for stable training
        clip_obs=10.0,       # Clip observations to ±10
        clip_reward=10.0,    # Clip rewards to ±10
        gamma=0.99           # Discount factor for reward normalization
    )
    print(f"   ✓ {n_envs} parallel training environments created with SubprocVecEnv + VecNormalize")
    
    # Create evaluation environment with Monitor + VecNormalize
    print("\n2. Creating evaluation environment...")
    eval_env = DummyVecEnv([make_env('val', symbol=symbol, monitor=True)])
    eval_env = VecNormalize(
        eval_env,
        norm_obs=True,       # Use same obs normalization as training
        norm_reward=False,   # Don't normalize eval rewards (for accurate metrics)
        clip_obs=10.0,
        training=False       # Don't update normalization stats during eval
    )
    print(f"   ✓ Evaluation environment created with Monitor + VecNormalize")
    
    # Check environment
    if args.check_env:
        print("\n3. Checking environment...")
        check_env(StockTradingEnv(data_split='train', symbol=symbol), warn=True)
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
            learning_starts=config.SAC_CONFIG.get('learning_starts', 1000),  # Warmup period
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
    
    # Evaluation callback with VecNormalize sync
    # Need to sync normalization stats from train_env to eval_env
    def sync_envs_normalization(train_env, eval_env):
        """Sync VecNormalize running stats from train to eval env"""
        eval_env.obs_rms = train_env.obs_rms
        eval_env.ret_rms = train_env.ret_rms
    
    # Custom callback to sync before evaluation
    from stable_baselines3.common.callbacks import BaseCallback
    
    class SyncNormalizeCallback(BaseCallback):
        """Callback to sync VecNormalize stats before evaluation"""
        def __init__(self, train_env, eval_env, sync_freq=None):
            super().__init__()
            self.train_env = train_env
            self.eval_env = eval_env
            self.sync_freq = sync_freq or config.EVAL_FREQ
            
        def _on_step(self):
            # Sync before each evaluation
            if self.n_calls % self.sync_freq == 0:
                sync_envs_normalization(self.train_env, self.eval_env)
            return True
    
    class EntropyCoefCallback(BaseCallback):
        """Callback to log SAC training metrics to TensorBoard:
        - ent_coef: entropy coefficient (auto-tuned)
        - actor_loss, critic_loss, ent_coef_loss
        - learning_rate
        """
        def __init__(self, log_freq=1000, verbose=0):
            super().__init__(verbose)
            self.log_freq = log_freq
            
        def _on_step(self):
            if self.n_calls % self.log_freq == 0:
                # Log entropy coefficient
                # Handle different SB3 versions: log_ent_coef (newer) or ent_coef_tensor (older)
                try:
                    if hasattr(self.model, 'log_ent_coef'):
                        ent_coef = self.model.log_ent_coef.exp().item()
                    elif hasattr(self.model, 'ent_coef_tensor'):
                        ent_coef = self.model.ent_coef_tensor.exp().item()
                    else:
                        # Fixed ent_coef (not auto-tuned)
                        ent_coef = self.model.ent_coef
                    self.logger.record("train/ent_coef", ent_coef)
                except Exception:
                    pass  # Skip if unable to get ent_coef
                
                # Log learning rate (handle both constant and scheduled LR)
                if callable(self.model.learning_rate):
                    current_lr = self.model.learning_rate(self.model._current_progress_remaining)
                else:
                    current_lr = self.model.learning_rate
                self.logger.record("train/learning_rate", current_lr)
                
                # Note: actor_loss, critic_loss, ent_coef_loss are already logged 
                # by SB3's SAC.train() method internally after each gradient step.
                # They appear in TensorBoard as train/actor_loss, train/critic_loss, train/ent_coef_loss
                
            return True
    
    class GPUMemoryCallback(BaseCallback):
        """Callback to monitor and log GPU memory usage"""
        def __init__(self, log_freq=5000, verbose=0):
            super().__init__(verbose)
            self.log_freq = log_freq
            
        def _on_step(self):
            if self.n_calls % self.log_freq == 0 and torch.cuda.is_available():
                allocated = torch.cuda.memory_allocated() / 1e9
                reserved = torch.cuda.memory_reserved() / 1e9
                total = torch.cuda.get_device_properties(0).total_memory / 1e9
                
                # Log to TensorBoard
                self.logger.record("system/gpu_memory_allocated_gb", allocated)
                self.logger.record("system/gpu_memory_reserved_gb", reserved)
                self.logger.record("system/gpu_memory_usage_pct", (allocated / total) * 100)
                
                # Print to console
                print(f"\n🖥️  GPU Memory: {allocated:.2f}GB / {total:.2f}GB ({allocated/total*100:.1f}%)")
            return True
    
    sync_callback = SyncNormalizeCallback(train_env, eval_env)
    ent_coef_callback = EntropyCoefCallback(log_freq=1000)
    gpu_callback = GPUMemoryCallback(log_freq=5000)
    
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
    
    callbacks = [sync_callback, eval_callback, checkpoint_callback, ent_coef_callback, gpu_callback]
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
    parser.add_argument('--symbol', type=str, default='all',
                       help='Stock symbol to train on. Use "all" for multi-stock (default: all)')
    parser.add_argument('--check-env', action='store_true',
                       help='Check environment before training')
    parser.add_argument('--cpu-only', action='store_true',
                       help='Force CPU usage (GPU used by default if available)')
    parser.add_argument('--n-envs', type=int, default=N_ENVS,
                       help=f'Number of parallel environments (default: {N_ENVS})')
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
