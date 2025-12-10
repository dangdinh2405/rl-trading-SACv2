# 🚀 SAC v2 RL Trading System

**Deep Reinforcement Learning trading agent cho thị trường chứng khoán Việt Nam (VN30) với T+2 settlement.**

[![Python](https://img.shields.io/badge/Python-3.9+-blue.svg)](https://python.org)
[![SAC](https://img.shields.io/badge/Algorithm-SAC%20v2-green.svg)](https://arxiv.org/abs/1801.01290)
[![Stable-Baselines3](https://img.shields.io/badge/Framework-SB3-orange.svg)](https://stable-baselines3.readthedocs.io/)

---
## :computer: Demo
![](./images/1.png)
## ✨ Features

| Feature | Description |
|---------|-------------|
| **T+2 Settlement** | Tuân thủ quy tắc T+2 của thị trường VN (mua ngày T, bán được ngày T+2) |
| **Curriculum Learning** | 4-stage training từ đơn giản → phức tạp |
| **Symbol Embedding** | 1 agent giao dịch 10 mã cổ phiếu qua learnable embeddings |
| **Regime Detection** | Nhận diện xu hướng thị trường (trending/sideways/volatile) |
| **Triple Barrier** | Take-profit, stop-loss, và timeout tự động |
| **Noise Reduction** | Wavelet denoising + multi-timeframe features |
| **Realtime Dashboard** | Web UI xem khuyến nghị realtime |

---

## 📦 Data

**10 mã VN30** với dữ liệu nến 1-phút (2023-09 → 2025-12):

`CTG` `FPT` `MBB` `MSN` `POW` `TCB` `VCB` `VCI` `VHM` `VJC`

---

## 🚀 Quick Start

```bash
# 1. Setup
python -m venv venv && venv\Scripts\activate
pip install -r requirements.txt

# 2. Preprocess data
python utils/preprocessing.py

# 3. Train (Stage 1 → Stage 4)
python train.py

# 4. Monitor
tensorboard --logdir=models/logs/

# 5. Evaluate
python evaluate.py
```

---

## 📚 Curriculum Learning (4 Stages)

```
Stage 1: Pure Alpha      │ No fees, instant settlement → Learn buy/sell timing
Stage 2: + Costs         │ Add transaction fees + turnover penalty  
Stage 3: + Settlement    │ Add T+2 + Triple Barrier
Stage 4: Full System     │ Add Regime-aware position sizing
```

Chỉnh `CURRICULUM_STAGE` trong `config.py` để chọn stage.

---

## 🧠 Architecture

```
Observation (135 dims)
├── Symbol Embedding (8)
├── Portfolio State (5): balance, shares, T+0/T+1/T+2
├── OHLCV History (20 candles)
├── Technical Indicators: RSI, MACD, BB, SMA, EMA
├── Regime Features: ADX, ATR, Volume
└── Time Features: hour, minute, dayofweek

Action: Continuous [-1, +1]
  -1 = 100% cash (sell all)
   0 = 50/50 equity/cash
  +1 = 100% equity (buy max)

Reward: Log Return + Penalties
```

---

## 📁 Structure

```
rl-trading/
├── envs/stock_trading_env.py    # Gym environment
├── models/symbol_embedding.py   # Symbol embeddings
├── utils/
│   ├── preprocessing.py         # Feature engineering
│   ├── regime_detector.py       # Market regime
│   ├── triple_barrier.py        # TP/SL/Timeout
│   └── noise_reducer.py         # Wavelet denoising
├── realtime/                    # Web dashboard
├── train.py                     # Training script
├── evaluate.py                  # Evaluation
└── config.py                    # All configs
```

---

## ⚙️ Config Highlights

```python
# config.py
CURRICULUM_STAGE = 1       # 1-4
INITIAL_BALANCE = 100M VND
TRANSACTION_COST = 0.05%
EPISODE_LENGTH = 240-4800  # Based on stage

SAC_CONFIG = {
    'learning_rate': 1e-5,
    'batch_size': 8192,
    'buffer_size': 1M,
    'net_arch': [512, 512]
}
```

---

## 📊 Realtime Dashboard

```bash
cd realtime
python cli.py --symbol MBB
```

Web UI tại `http://localhost:8080` hiển thị:
- Candlestick chart realtime
- AI recommendation (BUY/SELL/HOLD)
- Portfolio status

---

## 📈 References

- [Soft Actor-Critic (SAC)](https://arxiv.org/abs/1801.01290)
- [Stable-Baselines3](https://stable-baselines3.readthedocs.io/)
- [Gymnasium](https://gymnasium.farama.org/)
