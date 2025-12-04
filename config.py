"""
Configuration file for SAC v2 RL Trading System
FIXED VERSION - Stable training
"""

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
TRANSACTION_COST = 0.0005  # 0.15% per trade
T_PLUS = 2  # T+2 settlement

# Environment parameters
INITIAL_BALANCE = 100_000_000  # 100 million VND
LOOKBACK_WINDOW = 20
EPISODE_LENGTH = 240

# Symbol embedding
EMBEDDING_DIM = 8
NUM_SYMBOLS = len(SYMBOLS)

# Technical indicators
INDICATOR_PERIODS = {
    'sma': [5, 10, 20, 50],
    'ema': [5, 10, 20],
    'rsi': 14,
    'macd': (12, 26, 9),
    'bb': (20, 2),
}

# SAC hyperparameters - FIXED FOR STABILITY
SAC_CONFIG = {
    'learning_rate': 1e-4,        # ↓ Reduced for stability
    'buffer_size': 1_000_000,     # ↓ Back to default
    'batch_size': 256,            # ↓ Smaller for stability  
    'tau': 0.005,
    'gamma': 0.99,
    'train_freq': 1,
    'gradient_steps': 1,
    'ent_coef': 0.5,  # FIXED (was 'auto', got too high at 28)
    'target_entropy': 'auto',
    'policy_kwargs': {
        'net_arch': [256, 256],   # ↓ Back to default for stability
        'optimizer_kwargs': {
            'eps': 1e-5,          # ✓ Add for numerical stability
        }
    }
}

# Training parameters
TOTAL_TIMESTEPS = 2_000_000      # ↑ Increased to 2M for better learning
EVAL_FREQ = 10_000
CHECKPOINT_FREQ = 50_000
N_EVAL_EPISODES = 10

# Data split
TRAIN_RATIO = 0.7
VAL_RATIO = 0.15
TEST_RATIO = 0.15
