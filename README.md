# SAC v2 RL Trading System for VN30 Stocks

Reinforcement Learning trading agent using Soft Actor-Critic (SAC) v2 algorithm for Vietnamese stock market with T+2 settlement.

## Features

- **T+2 Settlement**: Properly implements Vietnamese market's T+2 settlement rule
- **Symbol Embedding**: Single agent learns to trade 10 different stocks via learnable embeddings
- **Continuous Actions**: Smooth buy/sell decisions in [-1, 1] range
- **Technical Indicators**: RSI, MACD, Bollinger Bands, SMA, EMA, OBV, ROC
- **Long-Only Strategy**: No short selling (market constraint)

## Dataset

10 VN30 stocks with 1-minute candle data (2023-09-11 to 2025-12-04):
- **Banks**: MBB, TCB, VCB, CTG
- **Energy**: POW
- **Tech**: FPT
- **Real Estate**: VHM, VIC/VCI
- **Airlines**: VJC
- **Retail**: MSN

## Installation

```bash
# Create virtual environment (recommended)
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

## Quick Start

### 1. Preprocess Data

```bash
python utils/preprocessing.py
```

This will:
- Load CSV files from `VN30/` directory
- Calculate technical indicators
- Normalize features
- Split into train/val/test sets (70%/15%/15%)
- Save processed data to `data/processed/`

### 2. Train Model

```bash
# Full training (1M timesteps, ~几 hours on GPU)
python train.py

# Quick test run
python train.py --test-mode

# Custom training
python train.py --total-timesteps 500000 --check-env
```

**Monitor Training:**
```bash
tensorboard --logdir=models/logs/
```
Open http://localhost:6006 to see training progress.

### 3. Evaluate Model

```bash
# Evaluate best model on test set
python evaluate.py

# Evaluate specific model
python evaluate.py --model models/checkpoints/sac_trading_500000_steps.zip

# Evaluate on specific symbols
python evaluate.py --symbols MBB TCB VCB --n-episodes 20
```

## Project Structure

```
E:\rl-trading\
├── VN30/                      # Raw CSV data (10 stocks)
├── data/processed/            # Preprocessed data with indicators
├── models/
│   ├── checkpoints/          # Model checkpoints
│   ├── logs/                 # Tensorboard logs
│   ├── symbol_embedding.py   # Symbol embedding network
│   └── __init__.py
├── envs/
│   ├── stock_trading_env.py  # Custom Gym environment
│   └── __init__.py
├── utils/
│   ├── indicators.py         # Technical indicators
│   ├── preprocessing.py      # Data preprocessing
│   └── __init__.py
├── config.py                 # Configuration
├── train.py                  # Training script
├── evaluate.py               # Evaluation script
├── requirements.txt          # Dependencies
└── README.md                 # This file
```

## Configuration

Edit `config.py` to customize:

- **Environment**: Initial balance, episode length, transaction costs
- **SAC Hyperparameters**: Learning rate, buffer size, network architecture
- **Trading Rules**: T+2 settlement period, lookback window
- **Technical Indicators**: Periods for SMA, EMA, RSI, etc.

## How It Works

### T+2 Settlement

Vietnamese stock market uses T+2 settlement:
- Stocks bought on day T can only be sold on day T+2 or later
- Environment tracks 3 buckets of shares:
  - **T+0**: Bought today (sellable in 2 days)
  - **T+1**: Bought yesterday (sellable tomorrow)
  - **T+2**: Sellable today

### Symbol Embedding

- Each stock has a learnable 8-dimensional embedding vector
- Agent receives stock embedding concatenated with observation
- Single neural network learns stock-specific patterns
- Each episode randomly selects one stock to trade

### Action Space

Continuous action in [-1, 1]:
- **-1**: Sell all T+2 shares (maximum sell)
- **0**: Hold (no action)
- **+1**: Buy maximum shares with available cash

### Observation Space

- Symbol embedding (8 dims)
- Portfolio state: balance, shares, T+0/T+1/T+2 buckets
- Historical OHLCV (last 20 candles)
- Technical indicators (RSI, MACD, Bollinger Bands, etc.)
- Time features (hour, minute, day of week)

### Reward Function

```python
reward = (portfolio_value_t - portfolio_value_t-1) / portfolio_value_t-1
```

Percentage change in portfolio value, accounting for:
- Price changes
- Transaction costs (0.15%)
- T+2 settlement constraints

## Results

After training, you'll see:
- Training progress in Tensorboard
- Best model saved to `models/checkpoints/best_model.zip`
- Evaluation results with per-stock performance
- Plots: returns by symbol, Sharpe ratios, return distribution

## Troubleshooting

**Error: "Data file not found"**
- Ensure CSV files are in `VN30/` directory
- Check file names match stock symbols (e.g., `MBB.csv`)

**Error: "Not enough data for symbol"**
- CSV file too small for lookback window + episode length
- Reduce `EPISODE_LENGTH` or `LOOKBACK_WINDOW` in `config.py`

**Poor performance**
- Try longer training (`--total-timesteps 2000000`)
- Adjust learning rate in `config.py`
- Check data quality (missing values, outliers)
- Ensure proper train/val/test split (chronological)

**Out of memory**
- Reduce `buffer_size` in `config.py`
- Reduce `batch_size`
- Use CPU instead of GPU (`--use-gpu` flag)

## Advanced Usage

### Custom Symbols

Edit `config.py`:
```python
SYMBOLS = ['MBB', 'VCB', 'TCB']  # Only train on these
```

### Hyperparameter Tuning

Modify `SAC_CONFIG` in `config.py`:
```python
SAC_CONFIG = {
    'learning_rate': 1e-4,      # Lower = more stable
    'buffer_size': 500_000,     # Smaller = less memory
    'batch_size': 128,          # Smaller = faster updates
    'gamma': 0.995,             # Higher = longer horizon
    # ...
}
```

### Continue Training

```python
from stable_baselines3 import SAC

model = SAC.load("models/checkpoints/best_model.zip")
model.set_env(train_env)
model.learn(total_timesteps=500_000)  # Continue training
```

## License

This project is for educational purposes.

## References

- [Soft Actor-Critic (SAC)](https://arxiv.org/abs/1801.01290)
- [Stable-Baselines3](https://stable-baselines3.readthedocs.io/)
- [Gymnasium](https://gymnasium.farama.org/)
