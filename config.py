"""
Configuration file for SAC v2 RL Trading System with Curriculum Learning
FIXED VERSION - Stable training with progressive difficulty
"""

# ===== CURRICULUM LEARNING =====
# Stage 1: Pure alpha (no fees, instant settlement, simple reward)
# Stage 2: Add fees + turnover penalty  
# Stage 3: Add T+2 settlement
# Stage 4: Full system (triple barrier + regime)
CURRICULUM_STAGE = 4  # SET THIS: 1, 2, 3, or 4

# Stage-specific feature flags
if CURRICULUM_STAGE == 1:
    # Stage 1: Learn basic alpha
    USE_TRANSACTION_COST = False
    USE_T_PLUS = False
    USE_TURNOVER_PENALTY = False
    USE_TRIPLE_BARRIER = False
    USE_REGIME_AWARE = False
elif CURRICULUM_STAGE == 2:
    # Stage 2: Add costs
    USE_TRANSACTION_COST = True
    USE_T_PLUS = False
    USE_TURNOVER_PENALTY = True
    USE_TRIPLE_BARRIER = False
    USE_REGIME_AWARE = False
elif CURRICULUM_STAGE == 3:
    # Stage 3: Add settlement
    USE_TRANSACTION_COST = True
    USE_T_PLUS = True
    USE_TURNOVER_PENALTY = True
    USE_TRIPLE_BARRIER = True
    USE_REGIME_AWARE = False
else:  # Stage 4
    # Stage 4: Full complexity
    USE_TRANSACTION_COST = True
    USE_T_PLUS = True
    USE_TURNOVER_PENALTY = True
    USE_TRIPLE_BARRIER = True
    USE_REGIME_AWARE = True

print(f"\n{'='*60}")
print(f"CURRICULUM STAGE {CURRICULUM_STAGE}")
print(f"Transaction Cost: {USE_TRANSACTION_COST}")
print(f"T+2 Settlement: {USE_T_PLUS}")
print(f"Turnover Penalty: {USE_TURNOVER_PENALTY}")
print(f"Triple Barrier: {USE_TRIPLE_BARRIER}")
print(f"Regime Aware: {USE_REGIME_AWARE}")
print(f"{'='*60}\n")


# Stock symbols
SYMBOLS = ['CTG', 'FPT', 'MBB', 'MSN', 'POW', 'TCB', 'VCB', 'VCI', 'VHM', 'VJC']
SYMBOL_TO_IDX = {symbol: idx for idx, symbol in enumerate(SYMBOLS)}

# Data paths
DATA_DIR = 'VN30'
PROCESSED_DIR = 'data/processed'
MODEL_DIR = 'models'
CHECKPOINT_DIR = 'models/checkpoints'
LOG_DIR = 'models/logs'

# Market parameters
TRADING_DAYS_PER_YEAR = 252
MINUTES_PER_DAY = 240
TRANSACTION_COST = 0.0005  # 0.05% per trade (reduced for learning)
T_PLUS = 2  # T+2 settlement

# Environment parameters
INITIAL_BALANCE = 100_000_000  # 100 million VND
LOOKBACK_WINDOW = 20  # Number of historical candles in observation

# Episode length varies by curriculum stage for faster feedback early on
if CURRICULUM_STAGE == 1:
    EPISODE_LENGTH = 240   # 1 trading day - fast feedback for Stage 1
elif CURRICULUM_STAGE == 2:
    EPISODE_LENGTH = 480   # 2 trading days
elif CURRICULUM_STAGE == 3:
    EPISODE_LENGTH = 2400  # 10 trading days - T+2 requires longer episodes
else:  # Stage 4
    EPISODE_LENGTH = 4800  # 20 trading days - full complexity needs more time

# Symbol embedding
EMBEDDING_DIM = 8
NUM_SYMBOLS = len(SYMBOLS)

# Regime Classification Parameters
REGIME_CONFIG = {
    'adx_trending_threshold': 25,
    'adx_sideways_threshold': 20,
    'volume_low_threshold': 0.8,
    'atr_volatile_threshold': 1.5,
}

# Triple Barrier Parameters
TRIPLE_BARRIER = {
    'profit_pct': 0.005,   # 0.5% profit target
    'loss_pct': 0.003,     # 0.3% stop loss
    'timeout': 30,         # 30 minutes max hold
}

# Regime-Based Position Sizing
MAX_POSITION_BY_REGIME = {
    'trending': 0.8,    # Can use up to 80% capital
    'sideways': 0.4,    # Conservative 40%
    'volatile': 0.3,    # Small 30% positions
    'low_volume': 0.0   # NO TRADING
}

# Technical indicators
INDICATOR_PERIODS = {
    'sma': [5, 10, 20, 50],
    'ema': [5, 10, 20],
    'rsi': 14,
    'macd': (12, 26, 9),
    'bb': (20, 2),
}

# ============================================================================
# SAC HYPERPARAMETERS - STAGE 1 OPTIMIZED
# ============================================================================
SAC_CONFIG = {
    'learning_rate': 1e-5,        # ↑ Higher for Stage 1 (simpler task, learn fast)
    'buffer_size': 1_000_000,
    'batch_size': 8192,           # Larger batch for stability across stocks
    'tau': 0.005,                 # Moderate target network update
    'gamma': 0.98,
    'train_freq': 1,
    'gradient_steps': 1,          # ↑ 2 gradient steps for faster learning
    'learning_starts': 50000,
    'ent_coef': 'auto_0.3',       # ↑ Higher entropy for exploration (Stage 1)
    'target_entropy': 'auto',
    'policy_kwargs': {
        'net_arch': {
            'pi': [512, 256],     # Policy network for 10 stocks
            'qf': [512, 512]      # Q-network size
        },
        'optimizer_kwargs': {
            'eps': 1e-5,
            'weight_decay': 1e-3, # Moderate L2 regularization
        }
    }
}

# Training parameters
TOTAL_TIMESTEPS = 10_000_000
# With SubprocVecEnv: actual_freq = EVAL_FREQ × n_envs
# So EVAL_FREQ=1500 × 8 envs = 12000 total timesteps between evals
EVAL_FREQ = 24000      # Per-env freq (total = 1500 × 8 = 12000)
CHECKPOINT_FREQ = 4800  # Same as eval freq
N_EVAL_EPISODES = 10

# Data split - MORE VALIDATION to prevent overfitting!
TRAIN_RATIO = 0.60   # ↓ Reduced from 0.70
VAL_RATIO = 0.25     # ↑ Increased from 0.15  
TEST_RATIO = 0.15
