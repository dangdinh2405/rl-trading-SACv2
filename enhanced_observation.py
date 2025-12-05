"""
Enhanced Markovian observation space for SAC
Drop-in replacement for _get_observation() in stock_trading_env.py
"""
import numpy as np
import pandas as pd

def get_enhanced_observation(self) -> np.ndarray:
    """
    Construct observation with Markovian features for better SAC learning
    
    Features:
    - Returns instead of absolute prices
    - Position ratios (cash_ratio, position_ratio)
    - Unrealized PnL
    - Rolling statistics (returns, volatility)
    - Normalized indicators
    - Cyclic time encoding
    """
    idx = self.start_idx + self.current_step
    
    # 1. Symbol embedding
    symbol_idx = config.SYMBOL_TO_IDX[self.current_symbol]
    symbol_onehot = np.zeros(config.NUM_SYMBOLS, dtype=np.float32)
    symbol_onehot[symbol_idx] = 1.0
    
    # 2. Regime features
    regime_onehot = self.regime_detector.get_one_hot(self.current_regime)
    regime_features = np.array([self.regime_confidence], dtype=np.float32)
    
    # 3. Enhanced Portfolio State (MARKOVIAN!)
    current_price = self._get_current_price()
    portfolio_value = self.balance + (self.total_shares * current_price)
    
    # Position metrics
    equity = portfolio_value if portfolio_value > 0 else 1.0
    position_value = self.total_shares * current_price
    position_ratio = position_value / equity  # 0=full cash, 1=full invested
    cash_ratio = self.balance / equity
    
    # Unrealized PnL
    if hasattr(self, 'position_entry_price') and self.position_entry_price and self.total_shares > 0:
        unrealized_pnl = (current_price - self.position_entry_price) / self.position_entry_price
    else:
        unrealized_pnl = 0.0
    
    # Overall return
    total_return = (equity - self.initial_portfolio_value) / self.initial_portfolio_value
    
    portfolio_state = np.array([
        cash_ratio,              # How much in cash (0-1)
        position_ratio,          # How much invested (0-1)
        unrealized_pnl,          # Current position P&L
        total_return,            # Overall performance
        self.t2_shares / 1000.0,  # T+2 tracking
        sum(self.t1_shares.values()) / 1000.0,
        sum(self.t0_shares.values()) / 1000.0,
    ], dtype=np.float32)
    
    # 4. Triple barrier state
    if self.triple_barrier.has_position():
        dist_to_profit, dist_to_loss = self.triple_barrier.get_distances_to_barriers(current_price)
        steps_ratio = self.steps_in_position / config.TRIPLE_BARRIER['timeout']
    else:
        dist_to_profit, dist_to_loss = 1.0, 1.0
        steps_ratio = 0.0
    
    barrier_state = np.array([
        dist_to_profit,
        dist_to_loss,
        steps_ratio
    ], dtype=np.float32)
   
    # 5. Price & Return History (USE RETURNS, NOT ABSOLUTE PRICES!)
    start = max(0, idx - self.lookback_window)
    end = idx
    
    if end - start < self.lookback_window:
        padding = self.lookback_window - (end - start)
        hist_data = self.current_data.iloc[start:end]
        pad_row = hist_data.iloc[0:1]
        hist_data = pd.concat([pd.concat([pad_row] * padding), hist_data])
    else:
        hist_data = self.current_data.iloc[start:end]
    
    # Calculate RETURNS
    close_prices = hist_data['close'].values
    returns = np.diff(close_prices, prepend=close_prices[0]) / (close_prices + 1e-8)
    
    # Normalize OHLCV by current price (relative)
    ohlcv_normalized = hist_data[['open', 'high', 'low', 'close']].values / (current_price + 1e-8)
    
    # Normalize volume
    volume_mean = hist_data['volume'].mean() + 1e-8
    volume_normalized = hist_data['volume'].values / volume_mean
    
    # Combine
    price_features = np.concatenate([
        returns.flatten(),
        ohlcv_normalized.flatten(),
        volume_normalized.flatten()
    ]).astype(np.float32)
    
    # 6. Rolling Statistics (CRITICAL for Markov!)
    recent_returns = returns[-20:] if len(returns) >= 20 else returns
    rolling_features = np.array([
        np.mean(returns[-5:]) if len(returns) >= 5 else 0,   # 5-step avg return
        np.mean(returns[-10:]) if len(returns) >= 10 else 0,  # 10-step
        np.mean(returns[-20:]) if len(returns) >= 20 else 0,  # 20-step
        np.std(recent_returns) if len(recent_returns) > 1 else 0,  # Volatility
    ], dtype=np.float32)
    
    # 7. Technical indicators (normalized!)
    indicator_cols = [col for col in self.current_data.columns 
                     if col not in ['time', 'open', 'high', 'low', 'close', 'volume',
                                   'hour', 'minute', 'day_of_week']]
    current_indicators = self.current_data.iloc[idx][indicator_cols].values.astype(np.float32)
    
    # Z-score normalization with rolling window
    if idx >= 20:
        indicator_history = self.current_data.iloc[idx-20:idx][indicator_cols].values
        ind_mean = indicator_history.mean(axis=0)
        ind_std = indicator_history.std(axis=0) + 1e-8
        current_indicators = (current_indicators - ind_mean) / ind_std
    
    # 8. Cyclic Time Features
    hour = self.current_data.iloc[idx]['hour']
    minute = self.current_data.iloc[idx]['minute']
    day_of_week = self.current_data.iloc[idx]['day_of_week']
    
    minute_of_day = hour * 60 + minute
    time_features = np.array([
        np.sin(2 * np.pi * minute_of_day / (24 * 60)),  # Cyclic encoding
        np.cos(2 * np.pi * minute_of_day / (24 * 60)),
        np.sin(2 * np.pi * day_of_week / 7),
        np.cos(2 * np.pi * day_of_week / 7),
    ], dtype=np.float32)
    
    # Concatenate all
    observation = np.concatenate([
        symbol_onehot,         # 10 dims
        regime_onehot,         # 4 dims  
        regime_features,       # 1 dim
        portfolio_state,       # 7 dims (enhanced!)
        barrier_state,         # 3 dims
        price_features,        # returns + normalized OHLCV + volume
        rolling_features,      # 4 dims
        current_indicators,    # ~20 dims (normalized)
        time_features,         # 4 dims (cyclic)
    ])
    
    # Safety clip
    observation = np.clip(observation, -10, 10)
    
    return observation


# To use: Replace _get_observation method in StockTradingEnv with this function
