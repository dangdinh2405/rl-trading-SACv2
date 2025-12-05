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
from utils.regime_detector import RegimeDetector
from utils.triple_barrier import TripleBarrier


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
        
        # === CURRICULUM LEARNING FLAGS ===
        self.use_transaction_cost = config.USE_TRANSACTION_COST
        self.use_t_plus = config.USE_T_PLUS
        self.use_turnover_penalty = config.USE_TURNOVER_PENALTY
        self.use_triple_barrier = config.USE_TRIPLE_BARRIER
        self.use_regime_aware = config.USE_REGIME_AWARE
        
        # Override transaction cost based on flag
        if not self.use_transaction_cost:
            self.transaction_cost = 0.0
        
        # Track performance
        self.initial_portfolio_value = initial_balance
        self.portfolio_values = []
        self.trades = []
        
        # === NEW: Regime Detection ===
        self.regime_detector = RegimeDetector(
            adx_trending_threshold=config.REGIME_CONFIG['adx_trending_threshold'],
            adx_sideways_threshold=config.REGIME_CONFIG['adx_sideways_threshold'],
            volume_low_threshold=config.REGIME_CONFIG['volume_low_threshold'],
            atr_volatile_threshold=config.REGIME_CONFIG['atr_volatile_threshold']
        )
        self.current_regime = 'sideways'
        self.regime_confidence = 0.5
        
        # === NEW: Triple Barrier System ===
        self.triple_barrier = TripleBarrier(
            profit_pct=config.TRIPLE_BARRIER['profit_pct'],
            loss_pct=config.TRIPLE_BARRIER['loss_pct'],
            timeout=config.TRIPLE_BARRIER['timeout']
        )
        self.position_entry_price = None
        self.steps_in_position = 0
        
        # === NEW: Benchmark Tracking for Excess Return ===
        self.benchmark_values = []  # Track buy-and-hold performance
        self.benchmark_shares = 0   # Buy-and-hold shares
        self.benchmark_initial_value = 0
        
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
        
        # Initialize benchmark (buy-and-hold from start)
        initial_price = float(self.current_data.iloc[self.start_idx]['close'])
        self.benchmark_shares = int(self.initial_balance / initial_price)
        self.benchmark_initial_value = self.benchmark_shares * initial_price
        self.benchmark_values = [self.benchmark_initial_value]
        
        # Detect initial regime
        self.current_regime, self.regime_confidence = self.regime_detector.detect(
            self.current_data,
            self.start_idx
        )
        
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
        
        # Update benchmark (buy-and-hold)
        benchmark_value = self.benchmark_shares * current_price
        self.benchmark_values.append(benchmark_value)
        
        # ===== BENCHMARK-BASED + TRIPLE BARRIER REWARD =====
        # Philosophy: Beat the benchmark + clear signals from barriers
        
        # Detect current market regime
        self.current_regime, self.regime_confidence = self.regime_detector.detect(
            self.current_data, 
            self.start_idx + self.current_step
        )
        
        # Calculate excess return vs benchmark
        prev_portfolio = self.portfolio_values[-2]
        prev_benchmark = self.benchmark_values[-2]
        
        portfolio_return = (portfolio_value - prev_portfolio) / prev_portfolio if prev_portfolio > 0 else 0
        benchmark_return = (benchmark_value - prev_benchmark) / prev_benchmark if prev_benchmark > 0 else 0
        
        # Excess return (alpha)
        excess_return = portfolio_return - benchmark_return
        
        # === CAREFUL SCALING for SAC ===
        # base_reward = excess_return * 1000.0  # More conservative scaling
        
        # CRITICAL: Clip to prevent gradient explosion
        base_reward = np.clip(excess_return, -0.005, 0.005)  # Max ±5 per step
        
        # Initialize reward
        reward = base_reward
        barrier_status = 'no_position'
        
        # Track position changes
        had_position_before = self.triple_barrier.has_position()
        has_position_now = self.total_shares > 0
        
        # Check if entering/exiting position
        if not had_position_before and has_position_now:
            # Entering position
            self.triple_barrier.enter_position(current_price, self.current_step)
            self.position_entry_price = current_price
            self.steps_in_position = 0
        elif had_position_before and not has_position_now:
            # Exited position
            self.triple_barrier.exit_position()
            self.position_entry_price = None
            self.steps_in_position = 0
        
        # If in position, check triple barriers for bonus/penalty
        barrier_bonus = 0.0
        if self.triple_barrier.has_position():
            self.steps_in_position += 1
            barrier_status, barrier_reward = self.triple_barrier.check_barriers(
                current_price, 
                self.current_step
            )
            
            if barrier_reward is not None:
                # Barrier hit! Add bonus/penalty (smaller scale)
                barrier_bonus = barrier_reward * 0.2  # ±2.0 max (was 0.5)
                
                # Regime-based scaling
                if self.current_regime == 'trending' and barrier_reward > 0:
                    barrier_bonus *= 1.2
                elif self.current_regime == 'volatile' and barrier_reward > 0:
                    barrier_bonus *= 1.3
                elif self.current_regime == 'low_volume':
                    barrier_bonus *= 0.5
                
                # Clip barrier bonus
                barrier_bonus = np.clip(barrier_bonus, -0.5, 0.5)
                
                # Position exited by barrier
                self.position_entry_price = None
                self.steps_in_position = 0
        
        # Opportunity cost: Penalize holding cash in trending market
        opportunity_cost = 0.0
        cash_ratio = self.balance / portfolio_value if portfolio_value > 0 else 1.0
        
        if self.current_regime == 'trending' and cash_ratio > 0.5:
            # Small continuous penalty (bounded)
            opportunity_cost = -0.01 * cash_ratio * self.regime_confidence
            opportunity_cost = np.clip(opportunity_cost, -0.05, 0.0)  # Max -0.5
        
        # === TURNOVER PENALTY (Anti-FOMO) - Curriculum ===
        turnover_penalty = 0.0
        if self.use_turnover_penalty and shares_traded != 0:
            # Turnover = (trade value / portfolio value)
            trade_value = abs(shares_traded) * current_price
            turnover = trade_value / portfolio_value if portfolio_value > 0 else 0
            
            # Penalty scales with turnover magnitude
            # Small trades (<5% portfolio) = minimal penalty
            # Large trades (>20% portfolio) = significant penalty
            base_turnover_penalty = -0.02 * turnover  # -2% per 100% turnover
            
            # Adjust by regime - allow more turnover in trending markets
            if self.current_regime == 'trending':
                turnover_multiplier = 0.5  # Reduce penalty in trends
            elif self.current_regime == 'volatile':
                turnover_multiplier = 1.5  # Increase penalty in volatility
            elif self.current_regime == 'low_volume':
                turnover_multiplier = 2.0  # Heavy penalty in low volume
            else:  # sideways
                turnover_multiplier = 1.0
            
            turnover_penalty = base_turnover_penalty * turnover_multiplier
            turnover_penalty = np.clip(turnover_penalty, -0.1, 0.0)  # Max -0.1
        
        # Final reward composition (all components bounded)
        reward = base_reward + barrier_bonus + opportunity_cost + turnover_penalty
        
        # Final safety clip (should not trigger if components are bounded)
        reward = np.clip(reward, -10.0, 10.0)  # Absolute max ±10 per step
        # ===== END ENHANCED REWARD =====
        
        # Move to next step
        self.current_step += 1
        
        # Check termination
        terminated = self.current_step >= self.episode_length
        truncated = portfolio_value <= 0  # Bankruptcy
        
        # NO MORE PENALTIES - Let pure PnL and exploration guide!
        # Agent was getting stuck preferring -0.1 penalty over trying to trade
        
        observation = self._get_observation()
        info = self._get_info()
        info['shares_traded'] = shares_traded
        info['current_price'] = current_price
        info['regime'] = self.current_regime
        info['regime_confidence'] = self.regime_confidence
        info['barrier_status'] = barrier_status
        info['steps_in_position'] = self.steps_in_position
        info['reward_components'] = {
            'excess_return': base_reward,
            'barrier_bonus': barrier_bonus,
            'opportunity_cost': opportunity_cost,
            'turnover_penalty': turnover_penalty,
            'total': reward
        }
        
        return observation, reward, terminated, truncated, info
    
    def _get_observation(self) -> np.ndarray:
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
    
    def _get_current_price(self) -> float:
        """Get current close price"""
        idx = self.start_idx + self.current_step
        return float(self.current_data.iloc[idx]['close'])
    
    def _update_t_plus_2(self):
        """Update T+2 buckets - move shares through settlement pipeline"""
        # Check if we've moved to a new day (every ~240 minutes)
        if self.current_step > 0 and self.current_step % config.MINUTES_PER_DAY == 0:
            self.current_date_idx += 1
            
            # Move shares through settlement pipeline
            # Shares bought on day X become sellable on day X+2
            
            # 1. Move T+1 shares (bought yesterday) to T+2 (sellable today)
            buydate_for_t2 = self.current_date_idx - 2  # Bought 2 days ago
            if buydate_for_t2 >= 0 and buydate_for_t2 in self.t1_shares:
                self.t2_shares += self.t1_shares[buydate_for_t2]
                del self.t1_shares[buydate_for_t2]  # Clean up
            
            # 2. Move T+0 shares (bought day before yesterday) to T+1
            buydate_for_t1 = self.current_date_idx - 1  # Bought 1 day ago  
            if buydate_for_t1 >= 0 and buydate_for_t1 in self.t0_shares:
                self.t1_shares[buydate_for_t1] = self.t0_shares[buydate_for_t1]
                del self.t0_shares[buydate_for_t1]  # Clean up
    
    def _execute_trade(self, action_value: float, current_price: float) -> int:
        """
        Execute trades to reach TARGET POSITION
        
        Action interpretation (TARGET POSITION RATIO):
        - action = -1.0: Target 0% equity (100% cash)
        - action =  0.0: Target 50% equity, 50% cash
        - action = +1.0: Target 100% equity (0% cash)
        
        Args:
            action_value: Action in [-1, 1] representing target equity ratio
            current_price: Current stock price
            
        Returns:
            Number of shares traded (positive=buy, negative=sell)
        """
        # Safety check
        if current_price <= 0:
            return 0
        
        shares_traded = 0
        
        # Calculate TARGET position ratio from action
        # Map [-1, 1] → [0, 1] where 0 = all cash, 1 = all equity
        target_equity_ratio = (action_value + 1.0) / 2.0  # -1→0, 0→0.5, +1→1
        target_equity_ratio = np.clip(target_equity_ratio, 0.0, 1.0)
        
        # Calculate CURRENT portfolio state
        portfolio_value = self.balance + (self.total_shares * current_price)
        if portfolio_value <= 0:
            return 0
        
        current_equity_ratio = (self.total_shares * current_price) / portfolio_value
        
        # Calculate TARGET shares
        target_equity_value = portfolio_value * target_equity_ratio
        target_shares = int(target_equity_value / current_price)
        
        # Calculate SHARES TO TRADE
        shares_delta = target_shares - self.total_shares
        
        # Ignore tiny adjustments (less than 1% of portfolio)
        min_trade_value = portfolio_value * 0.01
        min_trade_shares = max(1, int(min_trade_value / current_price))
        
        if abs(shares_delta) < min_trade_shares:
            return 0  # Position close enough to target
        
        # Execute BUY or SELL to reach target
        if shares_delta > 0:  # Need to BUY
            # Check if we have enough cash
            cost = shares_delta * current_price * (1 + self.transaction_cost)
            
            if cost <= self.balance:
                # Can afford full rebalance
                shares_to_buy = shares_delta
            else:
                # Can only afford partial
                shares_to_buy = int(self.balance / (current_price * (1 + self.transaction_cost)))
            
            if shares_to_buy > 0:
                actual_cost = shares_to_buy * current_price * (1 + self.transaction_cost)
                self.balance -= actual_cost
                self.total_shares += shares_to_buy
                
                # Add to T+0 bucket - key is BUY date!
                self.t0_shares[self.current_date_idx] += shares_to_buy
                
                shares_traded = shares_to_buy
                self.trades.append({
                    'step': self.current_step,
                    'action': 'buy',
                    'shares': shares_to_buy,
                    'price': current_price,
                    'cost': actual_cost,
                    'target_ratio': target_equity_ratio
                })
        
        elif shares_delta < 0:  # Need to SELL
            shares_to_sell = abs(shares_delta)
            
            # Can only sell T+2 shares (already settled)
            max_sellable = self.t2_shares
            shares_to_sell = min(shares_to_sell, max_sellable)
            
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
                    'proceeds': proceeds,
                    'target_ratio': target_equity_ratio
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
            'total_return': (portfolio_value - self.initial_portfolio_value) / self.initial_portfolio_value,
            'regime': self.current_regime,
            'regime_confidence': self.regime_confidence,
            'barrier_status': 'no_position' if not self.triple_barrier.has_position() else 'holding',
            'steps_in_position': self.steps_in_position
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
