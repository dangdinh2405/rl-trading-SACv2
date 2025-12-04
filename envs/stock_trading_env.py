"""
Stock Trading Environment with T+2 Settlement
Custom Gymnasium environment for Vietnamese stock market
"""
import gymnasium as gym
from gymnasium import spaces
import numpy as np
import pandas as pd
from typing import Dict, Tuple, Optional
import random
import os
import sys
from collections import defaultdict
from datetime import datetime, timedelta

# Add parent directory to path
current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)
if parent_dir not in sys.path:
    sys.path.insert(0, parent_dir)

import config
from utils.preprocessing import load_processed_data


class StockTradingEnv(gym.Env):
    """
    Custom Trading Environment with T+2 Settlement Rule
    
    Key Features:
    - T+2 settlement: stocks bought today can only be sold after 2 days
    - Symbol embedding: agent knows which stock it's trading
    - Continuous action space: [-1, 1] for buy/sell decisions
    - Long-only: no short selling
    """
    
    metadata = {'render_modes': ['human']}
    
    def __init__(self, 
                 data_split: str = 'train',
                 symbol: Optional[str] = None,
                 initial_balance: float = config.INITIAL_BALANCE,
                 lookback_window: int = config.LOOKBACK_WINDOW,
                 episode_length: int = config.EPISODE_LENGTH,
                 transaction_cost: float = config.TRANSACTION_COST):
        """
        Args:
            data_split: 'train', 'val', or 'test'
            symbol: Stock symbol (if None, randomly selected each episode)
            initial_balance: Starting cash
            lookback_window: Number of historical candles in observation
            episode_length: Number of steps per episode
            transaction_cost: Transaction cost as fraction (0.0015 = 0.15%)
        """
        super().__init__()
        
        self.data_split = data_split
        self.fixed_symbol = symbol
        self.initial_balance = initial_balance
        self.lookback_window = lookback_window
        self.episode_length = episode_length
        self.transaction_cost = transaction_cost
        
        # Load all stock data
        self.all_data = {}
        for sym in config.SYMBOLS:
            self.all_data[sym] = load_processed_data(sym, data_split)
        
        # Initialize with a default symbol to calculate observation space
        # This will be properly randomized in reset()
        self.current_symbol = self.fixed_symbol if self.fixed_symbol else config.SYMBOLS[0]
        self.current_data = self.all_data[self.current_symbol]
        self.current_step = 0
        self.start_idx = self.lookback_window  # Safe default for _get_observation()
        
        # Portfolio state
        self.balance = initial_balance
        self.total_shares = 0
        
        # T+2 settlement tracking
        # Key: settlement_date (step number), Value: number of shares
        self.t0_shares = defaultdict(int)  # Bought today, sellable on T+2
        self.t1_shares = defaultdict(int)  # Bought yesterday, sellable on T+1
        self.t2_shares = 0  # Sellable today
        
        self.current_date_idx = 0  # Track current "trading day"
        
        # Track performance
        self.initial_portfolio_value = initial_balance
        self.portfolio_values = []
        self.trades = []
        
        # Calculate observation space size
        # Symbol embedding (8) + portfolio state (5) + OHLCV lookback (5*20) + indicators (~20) + time (3)
        # We'll determine exact size from data
        sample_obs = self._get_observation()
        obs_size = len(sample_obs)
        
        # Define spaces
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(obs_size,), dtype=np.float32
        )
        
        # Action space: continuous [-1, 1]
        # -1 = sell all possible, 0 = hold, +1 = buy with all cash
        self.action_space = spaces.Box(
            low=-1.0, high=1.0, shape=(1,), dtype=np.float32
        )
    
    def reset(self, seed: Optional[int] = None, options: Optional[dict] = None) -> Tuple[np.ndarray, dict]:
        """Reset environment for new episode"""
        super().reset(seed=seed)
        
        # Select symbol for this episode
        if self.fixed_symbol is None:
            self.current_symbol = random.choice(config.SYMBOLS)
        else:
            self.current_symbol = self.fixed_symbol
        
        self.current_data = self.all_data[self.current_symbol]
        
        # Random starting point (ensure enough data for lookback + episode)
        max_start = len(self.current_data) - self.lookback_window - self.episode_length - 1
        if max_start < 0:
            raise ValueError(f"Not enough data for {self.current_symbol}")
        
        self.start_idx = random.randint(self.lookback_window, max_start)
        self.current_step = 0
        self.current_date_idx = 0
        
        # Reset portfolio
        self.balance = self.initial_balance
        self.total_shares = 0
        self.t0_shares.clear()
        self.t1_shares.clear()
        self.t2_shares = 0
        
        # Reset tracking
        self.initial_portfolio_value = self.initial_balance
        self.portfolio_values = [self.initial_balance]
        self.trades = []
        
        observation = self._get_observation()
        info = self._get_info()
        
        return observation, info
    
    def step(self, action: np.ndarray) -> Tuple[np.ndarray, float, bool, bool, dict]:
        """Execute one step"""
        action_value = float(action[0])
        
        # Get current price
        current_price = self._get_current_price()
        
        # Update T+2 settlement (check if we moved to a new day)
        self._update_t_plus_2()
        
        # Execute trade
        shares_traded = self._execute_trade(action_value, current_price)
        
        # Calculate portfolio value
        portfolio_value = self.balance + (self.total_shares * current_price)
        self.portfolio_values.append(portfolio_value)
        
        # ===== AGGRESSIVE REWARD SHAPING - ENCOURAGE LEARNING BY DOING =====
        # Base reward: percentage change in portfolio value
        prev_value = self.portfolio_values[-2]
        base_reward = (portfolio_value - prev_value) / prev_value if prev_value > 0 else 0
        
        # 1. STRONG bonus for taking action - LEARN BY DOING!
        action_bonus = 0.0
        if abs(shares_traded) > 0:
            action_bonus = 0.001  # ↑ 5x stronger! Encourage trading to learn
        
        # 2. STRONG penalty for excessive holding
        holding_penalty = 0.0
        if self.current_step > 30:  # Even earlier check
            recent_trades = [t for t in self.trades if t['step'] > self.current_step - 30]
            if len(recent_trades) == 0:
                holding_penalty = -0.0005  # ↑ 5x stronger penalty for not trading
        
        # 3. Bonus for portfolio utilization
        utilization_bonus = 0.0
        if self.total_shares > 0:
            investment_ratio = (self.total_shares * current_price) / portfolio_value
            if investment_ratio > 0.3:
                utilization_bonus = 0.0003  # ↑ 3x stronger
        
        # 4. Diversity bonus - encourage trying BOTH buy AND sell
        diversity_bonus = 0.0
        if self.current_step > 50:
            recent_buys = sum(1 for t in self.trades if t['step'] > self.current_step - 50 and t['action'] == 'buy')
            recent_sells = sum(1 for t in self.trades if t['step'] > self.current_step - 50 and t['action'] == 'sell')
            if recent_buys > 0 and recent_sells > 0:
                diversity_bonus = 0.0002  # Bonus for trying both directions
        
        # Final reward - learning by doing philosophy
        reward = base_reward + action_bonus + holding_penalty + utilization_bonus + diversity_bonus
        # ===== END AGGRESSIVE REWARD SHAPING =====
        
        # Move to next step
        self.current_step += 1
        
        # Check termination
        terminated = self.current_step >= self.episode_length
        truncated = portfolio_value <= 0  # Bankruptcy
        
        observation = self._get_observation()
        info = self._get_info()
        info['shares_traded'] = shares_traded
        info['current_price'] = current_price
        info['reward_components'] = {
            'base': base_reward,
            'action_bonus': action_bonus,
            'holding_penalty': holding_penalty,
            'utilization_bonus': utilization_bonus,
            'diversity_bonus': diversity_bonus
        }
        
        return observation, reward, terminated, truncated, info
    
    def _get_observation(self) -> np.ndarray:
        """Construct observation vector"""
        idx = self.start_idx + self.current_step
        
        # 1. Symbol embedding (will be replaced by learned embedding in training)
        symbol_idx = config.SYMBOL_TO_IDX[self.current_symbol]
        symbol_onehot = np.zeros(config.NUM_SYMBOLS, dtype=np.float32)
        symbol_onehot[symbol_idx] = 1.0
        
        # 2. Portfolio state
        current_price = self._get_current_price()
        portfolio_value = self.balance + (self.total_shares * current_price)
        
        portfolio_state = np.array([
            self.balance / self.initial_balance,  # Normalized balance
            self.total_shares / 1000.0,  # Normalized shares (arbitrary scale)
            self.t2_shares / 1000.0,  # Sellable shares today
            sum(self.t1_shares.values()) / 1000.0,  # Sellable tomorrow
            sum(self.t0_shares.values()) / 1000.0,  # Sellable in 2 days
        ], dtype=np.float32)
        
        # 3. Historical price data (OHLCV for last N candles)
        start = max(0, idx - self.lookback_window)
        end = idx
        
        if end - start < self.lookback_window:
            # Pad if necessary
            padding = self.lookback_window - (end - start)
            hist_data = self.current_data.iloc[start:end]
            pad_row = hist_data.iloc[0:1]
            hist_data = pd.concat([pd.concat([pad_row] * padding), hist_data])
        else:
            hist_data = self.current_data.iloc[start:end]
        
        ohlcv_cols = ['open', 'high', 'low', 'close', 'volume']
        ohlcv_data = hist_data[ohlcv_cols].values.flatten().astype(np.float32)
        
        # 4. Technical indicators (current values)
        indicator_cols = [col for col in self.current_data.columns 
                         if col not in ['time'] + ohlcv_cols + ['hour', 'minute', 'day_of_week']]
        current_indicators = self.current_data.iloc[idx][indicator_cols].values.astype(np.float32)
        
        # 5. Time features
        time_features = np.array([
            self.current_data.iloc[idx]['hour'] / 24.0,
            self.current_data.iloc[idx]['minute'] / 60.0,
            self.current_data.iloc[idx]['day_of_week'] / 7.0,
        ], dtype=np.float32)
        
        # Concatenate all features
        observation = np.concatenate([
            symbol_onehot,
            portfolio_state,
            ohlcv_data,
            current_indicators,
            time_features
        ])
        
        return observation
    
    def _get_current_price(self) -> float:
        """Get current close price"""
        idx = self.start_idx + self.current_step
        return float(self.current_data.iloc[idx]['close'])
    
    def _update_t_plus_2(self):
        """Update T+2 buckets (called at start of new trading day)"""
        # Check if we've moved to a new day (every ~240 minutes)
        if self.current_step > 0 and self.current_step % config.MINUTES_PER_DAY == 0:
            self.current_date_idx += 1
            
            # Move T+1 shares to T+2 (sellable today)
            if self.current_date_idx >= 1:
                self.t2_shares += self.t1_shares.get(self.current_date_idx - 1, 0)
            
            # Move T+0 shares to T+1
            if self.current_date_idx >= 2:
                settlement_date = self.current_date_idx
                self.t1_shares[settlement_date] = self.t0_shares.get(self.current_date_idx - 2, 0)
    
    def _execute_trade(self, action_value: float, current_price: float) -> int:
        """
        Execute buy/sell based on action
        
        Args:
            action_value: Action in [-1, 1]
            current_price: Current stock price
            
        Returns:
            Number of shares traded (positive=buy, negative=sell)
        """
        shares_traded = 0
        
        if action_value > 0.01:  # Buy
            # Calculate max shares we can buy with available cash
            max_shares = int(self.balance / (current_price * (1 + self.transaction_cost)))
            shares_to_buy = int(max_shares * action_value)
            
            if shares_to_buy > 0:
                cost = shares_to_buy * current_price * (1 + self.transaction_cost)
                if cost <= self.balance:
                    self.balance -= cost
                    self.total_shares += shares_to_buy
                    
                    # Add to T+0 bucket (sellable in 2 days)
                    settlement_date = self.current_date_idx + config.T_PLUS
                    self.t0_shares[settlement_date] += shares_to_buy
                    
                    shares_traded = shares_to_buy
                    self.trades.append({
                        'step': self.current_step,
                        'action': 'buy',
                        'shares': shares_to_buy,
                        'price': current_price,
                        'cost': cost
                    })
        
        elif action_value < -0.01:  # Sell
            # Can only sell T+2 shares (already settled)
            max_shares_to_sell = self.t2_shares
            shares_to_sell = int(max_shares_to_sell * abs(action_value))
            
            if shares_to_sell > 0:
                proceeds = shares_to_sell * current_price * (1 - self.transaction_cost)
                self.balance += proceeds
                self.total_shares -= shares_to_sell
                self.t2_shares -= shares_to_sell
                
                shares_traded = -shares_to_sell
                self.trades.append({
                    'step': self.current_step,
                    'action': 'sell',
                    'shares': shares_to_sell,
                    'price': current_price,
                    'proceeds': proceeds
                })
        
        return shares_traded
    
    def _get_info(self) -> dict:
        """Get additional info"""
        current_price = self._get_current_price()
        portfolio_value = self.balance + (self.total_shares * current_price)
        
        return {
            'symbol': self.current_symbol,
            'step': self.current_step,
            'balance': self.balance,
            'total_shares': self.total_shares,
            't2_sellable': self.t2_shares,
            't1_pending': sum(self.t1_shares.values()),
            't0_pending': sum(self.t0_shares.values()),
            'portfolio_value': portfolio_value,
            'total_return': (portfolio_value - self.initial_portfolio_value) / self.initial_portfolio_value
        }
    
    def render(self):
        """Render environment state"""
        info = self._get_info()
        print(f"\nStep {info['step']} | Symbol: {info['symbol']}")
        print(f"Balance: {info['balance']:,.0f} VND")
        print(f"Shares: {info['total_shares']} (T+2: {info['t2_sellable']}, T+1: {info['t1_pending']}, T+0: {info['t0_pending']})")
        print(f"Portfolio Value: {info['portfolio_value']:,.0f} VND")
        print(f"Return: {info['total_return']*100:.2f}%")


if __name__ == '__main__':
    # Test the environment
    print("Testing StockTradingEnv...")
    
    # First, need to preprocess data
    try:
        env = StockTradingEnv(data_split='train')
        print("✓ Environment created successfully")
        
        obs, info = env.reset()
        print(f"✓ Reset successful - Observation shape: {obs.shape}")
        print(f"  Trading symbol: {info['symbol']}")
        
        # Take a few random actions
        for i in range(5):
            action = env.action_space.sample()
            obs, reward, terminated, truncated, info = env.step(action)
            print(f"  Step {i+1}: reward={reward:.4f}, portfolio_value={info['portfolio_value']:,.0f}")
            
            if terminated or truncated:
                break
        
        print("✓ Environment test passed!")
        
    except Exception as e:
        print(f"✗ Error: {e}")
        print("  Note: Run 'python utils/preprocessing.py' first to preprocess data")
