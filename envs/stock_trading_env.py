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
from utils.noise_reducer import NoiseReducer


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
        
        # === NEW: Differential Sharpe Ratio (DSR) Tracking ===
        # Reference: Moody & Saffell (2001) - "Learning to Trade via Direct Reinforcement"
        self.dsr_eta = 0.01  # EMA decay factor for DSR
        self.return_ema = 0.0  # Exponential moving average of returns (A)
        self.return_sq_ema = 0.0  # EMA of squared returns (B)
        self.returns_history = []  # Store returns for analysis
        
        # === NEW: Noise Reducer for Observation ===
        # Wavelet denoising + EMA smoothing + Multi-scale features
        self.noise_reducer = NoiseReducer(
            wavelet='db4',
            wavelet_level=2,
            ema_spans=(5, 10, 20),
            threshold_mode='soft'
        )
        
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
        
        # Reset DSR tracking
        self.return_ema = 0.0
        self.return_sq_ema = 0.0
        self.returns_history = []
        
        # === NEW: Peak tracking for Drawdown Penalty ===
        self.peak_equity = self.initial_balance  # Track highest equity
        self.max_drawdown = 0.0  # Track max drawdown in episode
        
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
        
        # Calculate portfolio return
        prev_portfolio = self.portfolio_values[-2]
        prev_benchmark = self.benchmark_values[-2]
        
        portfolio_return = (portfolio_value - prev_portfolio) / prev_portfolio if prev_portfolio > 0 else 0
        benchmark_return = (benchmark_value - prev_benchmark) / prev_benchmark if prev_benchmark > 0 else 0
        
        # Store return for analysis
        self.returns_history.append(portfolio_return)
        
        # ===== PURE MARK-TO-MARKET REWARD =====
        # Simple: Reward = Equity change (scaled)
        # This automatically penalizes BOTH realized AND unrealized losses
        # No need for separate unrealized penalty - MtM catches everything!
        
        # MtM: Log return scaled for SAC
        log_return = np.log(1 + portfolio_return + 1e-8)
        base_reward = np.clip(log_return * 100, -2.0, 2.0)
        
        # Track drawdown (for info, not penalty)
        if portfolio_value > self.peak_equity:
            self.peak_equity = portfolio_value
        current_drawdown = (self.peak_equity - portfolio_value) / self.peak_equity
        self.max_drawdown = max(self.max_drawdown, current_drawdown)
        
        # No additional penalties on base reward - pure MtM!
        # Agent feels the pain of loss immediately through equity change
        
        # Initialize reward
        reward = base_reward
        barrier_status = 'no_position'
        barrier_bonus = 0.0
        
        # === TRIPLE BARRIER SYSTEM (Only Stage 3+) ===
        if self.use_triple_barrier:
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
            if self.triple_barrier.has_position():
                self.steps_in_position += 1
                barrier_status, barrier_reward = self.triple_barrier.check_barriers(
                    current_price, 
                    self.current_step
                )
                
                if barrier_reward is not None:
                    # Barrier hit! Add bonus/penalty
                    barrier_bonus = barrier_reward * 0.2
                    
                    # Regime-based scaling (only if regime aware)
                    if self.use_regime_aware:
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
        
        # Opportunity cost: Only enabled in Stage 2+ (when transaction cost is on)
        opportunity_cost = 0.0
        if self.use_transaction_cost:  # Stage 2+
            cash_ratio = self.balance / portfolio_value if portfolio_value > 0 else 1.0
            # Regime-aware opportunity cost (only if regime aware enabled)
            if self.use_regime_aware and self.current_regime == 'trending' and cash_ratio > 0.5:
                opportunity_cost = -0.01 * cash_ratio * self.regime_confidence
                opportunity_cost = np.clip(opportunity_cost, -0.05, 0.0)
        
        # === DYNAMIC TURNOVER PENALTY ===
        # Low volatility → High penalty (avoid noise trading)
        # High volatility → Low penalty (catch opportunities)
        turnover_penalty = 0.0
        if self.use_turnover_penalty and shares_traded != 0:
            trade_value = abs(shares_traded) * current_price
            turnover = trade_value / portfolio_value if portfolio_value > 0 else 0
            
            # Calculate recent volatility from returns history
            if len(self.returns_history) >= 20:
                recent_returns = self.returns_history[-20:]
                recent_volatility = np.std(recent_returns) * np.sqrt(240)  # Annualized
            else:
                recent_volatility = 0.01  # Default low volatility
            
            # Dynamic penalty: inverse relationship with volatility
            # Volatility < 1% (low) → penalty = -0.02 (high)
            # Volatility > 3% (high) → penalty = -0.003 (low)
            volatility_factor = np.clip(recent_volatility, 0.005, 0.05)
            dynamic_penalty_rate = 0.0001 / volatility_factor  # Inverse relationship
            dynamic_penalty_rate = np.clip(dynamic_penalty_rate, 0.003, 0.02)
            
            base_turnover_penalty = -dynamic_penalty_rate * turnover
            
            # Regime-aware multiplier (only if regime aware enabled)
            if self.use_regime_aware:
                if self.current_regime == 'trending':
                    turnover_multiplier = 0.5  # Allow more trading in trends
                elif self.current_regime == 'volatile':
                    turnover_multiplier = 0.7  # Also allow trading in volatile markets
                elif self.current_regime == 'low_volume':
                    turnover_multiplier = 2.0  # Penalize in low volume
                else:
                    turnover_multiplier = 1.0
            else:
                turnover_multiplier = 1.0  # No regime adjustment
            
            turnover_penalty = base_turnover_penalty * turnover_multiplier
            turnover_penalty = np.clip(turnover_penalty, -0.1, 0.0)
        
        # === PROFITABLE TRADE BONUS ===
        # Only reward SELL when it's profitable (not random trading)
        trade_bonus = 0.0
        if shares_traded < 0:  # SELL
            # Calculate unrealized PnL for this check
            if hasattr(self, 'position_entry_price') and self.position_entry_price and self.position_entry_price > 0:
                sell_pnl = (current_price - self.position_entry_price) / self.position_entry_price
            else:
                sell_pnl = 0.0
            
            # Only bonus if selling at profit
            if sell_pnl > 0:
                # Reward proportional to profit captured
                trade_bonus = 0.05 * min(sell_pnl, 0.02)  # Cap at 2% profit
            # No bonus (but no penalty) for selling at loss - let base_reward handle that
        
        # === MINIMUM FEE PENALTY ===
        # Fixed penalty for any trade (encourages meaningful trades only)
        min_fee_penalty = 0.0
        if shares_traded != 0:
            min_fee_penalty = -0.01  # Fixed cost for any trade
        
        # Final reward composition (all components bounded)
        reward = base_reward + barrier_bonus + opportunity_cost + turnover_penalty + trade_bonus + min_fee_penalty
        
        # Final safety clip (should not trigger if components are bounded)
        reward = np.clip(reward, -10.0, 10.0)  # Absolute max ±10 per step
        # ===== END ENHANCED REWARD =====
        
        # Move to next step
        self.current_step += 1
        
        # Check termination
        terminated = self.current_step >= self.episode_length
        
        # === EARLY TERMINATION: Survival Rule ===
        # "If you let account drop 15%, you're dead."
        # Clear lesson instead of gradual penalties
        MAX_DRAWDOWN_LIMIT = 0.15  # 15% max drawdown
        if current_drawdown >= MAX_DRAWDOWN_LIMIT:
            terminated = True
            reward = -10.0  # Strong negative reward for "dying"
        
        truncated = portfolio_value <= 0  # Bankruptcy
        
        observation = self._get_observation()
        info = self._get_info()
        info['shares_traded'] = shares_traded
        info['current_price'] = current_price
        info['regime'] = self.current_regime
        info['regime_confidence'] = self.regime_confidence
        info['barrier_status'] = barrier_status
        info['steps_in_position'] = self.steps_in_position
        info['reward_components'] = {
            'mtm_return': base_reward,  # Pure MtM reward
            'barrier_bonus': barrier_bonus,
            'opportunity_cost': opportunity_cost,
            'turnover_penalty': turnover_penalty,
            'trade_bonus': trade_bonus,
            'min_fee_penalty': min_fee_penalty,
            'total': reward
        }
        info['max_drawdown'] = self.max_drawdown
        info['current_drawdown'] = current_drawdown
        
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
            # T+2 settlement awareness - CRITICAL for knowing when can sell!
            self.t2_shares / max(self.total_shares, 1),  # Sellable ratio (0-1): what % of holdings can be sold
            sum(self.t1_shares.values()) / max(self.total_shares, 1),  # T+1 ratio (will be sellable tomorrow)
            sum(self.t0_shares.values()) / max(self.total_shares, 1),  # T+0 ratio (just bought today)
            float(self.t2_shares > 0),  # Binary: CAN SELL NOW? (1.0 if yes, 0.0 if no)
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
    
        # 5. Price & Return History with NOISE REDUCTION
        start = max(0, idx - self.lookback_window)
        end = idx
        
        if end - start < self.lookback_window:
            padding = self.lookback_window - (end - start)
            hist_data = self.current_data.iloc[start:end]
            pad_row = hist_data.iloc[0:1]
            hist_data = pd.concat([pd.concat([pad_row] * padding), hist_data])
        else:
            hist_data = self.current_data.iloc[start:end]
        
        # Calculate LOG RETURNS (better for normality and additivity)
        # log_return = log(P_t / P_{t-1}) = log(P_t) - log(P_{t-1})
        close_prices = hist_data['close'].values
        log_prices = np.log(close_prices + 1e-8)  # Add epsilon to avoid log(0)
        log_returns = np.diff(log_prices, prepend=log_prices[0])
        
        # === PIPELINE: Log Returns → Wavelet Denoise → VecNormalize ===
        denoised_returns, ema_features, wavelet_features = self.noise_reducer.process_returns(log_returns)
        
        # Denoise OHLC prices
        ohlc_cols = ['open', 'high', 'low', 'close']
        ohlcv_denoised = []
        for col in ohlc_cols:
            col_data = hist_data[col].values
            denoised = self.noise_reducer.wavelet_denoise(col_data)
            # Normalize by current price
            normalized = denoised / (current_price + 1e-8)
            ohlcv_denoised.append(normalized)
        ohlcv_denoised = np.array(ohlcv_denoised).T  # Shape: (lookback, 4)
        
        # Normalize volume with robust scaling
        volume_data = hist_data['volume'].values
        volume_normalized = self.noise_reducer.robust_scale(volume_data)
        
        # Combine price features (denoised)
        price_features = np.concatenate([
            denoised_returns.flatten(),      # Denoised returns
            ohlcv_denoised.flatten(),        # Denoised & normalized OHLC
            volume_normalized.flatten()      # Robust-scaled volume
        ]).astype(np.float32)
        
        # 6. Multi-Scale Features (from noise reducer)
        # EMA features at multiple scales + wavelet decomposition features
        rolling_features = np.concatenate([
            ema_features,        # EMA at 5, 10, 20 periods (3 dims)
            wavelet_features,    # Wavelet trend + volatility at scales (4 dims)
        ]).astype(np.float32)
        
        # ============ HYBRID APPROACH: INDICATOR PROCESSING ============
        # Group 2: Indicators - Keep raw/simple scaling (NO Z-score for interpretability)
        # This provides accurate context with minimal latency
        
        indicator_features = []
        row = self.current_data.iloc[idx]
        
        # RSI: Already bounded, divide by 100 → [0, 1]
        if 'rsi' in self.current_data.columns:
            rsi = row['rsi'] / 100.0
            indicator_features.append(np.clip(rsi, 0, 1))
        
        # PPO (Percentage Price Oscillator): Divide by 10 → typically [-0.5, 0.5]
        if 'ppo' in self.current_data.columns:
            ppo = row['ppo'] / 10.0
            ppo_signal = row['ppo_signal'] / 10.0
            ppo_hist = row['ppo_histogram'] / 5.0
            indicator_features.extend([
                np.clip(ppo, -1, 1),
                np.clip(ppo_signal, -1, 1),
                np.clip(ppo_hist, -1, 1)
            ])
        
        # Bollinger %B: Already in [0, 1] range (can exceed if outside bands)
        if 'bb_percent_b' in self.current_data.columns:
            bb_pct_b = np.clip(row['bb_percent_b'], 0, 1)
            indicator_features.append(bb_pct_b)
        
        # ROC: Divide by 100 → typically [-0.1, 0.1]
        if 'roc' in self.current_data.columns:
            roc = row['roc'] / 100.0
            indicator_features.append(np.clip(roc, -1, 1))
        
        # SMA/EMA ratios (price relative) - More stable than absolute
        if 'sma_5' in self.current_data.columns:
            sma_5_ratio = row['sma_5'] / (current_price + 1e-8) - 1.0
            sma_10_ratio = row['sma_10'] / (current_price + 1e-8) - 1.0
            sma_20_ratio = row['sma_20'] / (current_price + 1e-8) - 1.0
            indicator_features.extend([
                np.clip(sma_5_ratio * 10, -1, 1),
                np.clip(sma_10_ratio * 10, -1, 1),
                np.clip(sma_20_ratio * 10, -1, 1)
            ])
        
        # Volume ratio (current vs MA)
        if 'volume_ma' in self.current_data.columns:
            vol_ratio = row['volume'] / (row['volume_ma'] + 1e-8) - 1.0
            indicator_features.append(np.clip(vol_ratio, -2, 2))
        
        # VWAP deviation (price vs VWAP)
        if 'vwap' in self.current_data.columns:
            vwap_dev = (current_price - row['vwap']) / (row['vwap'] + 1e-8)
            indicator_features.append(np.clip(vwap_dev * 10, -1, 1))
        
        # === MULTI-TIMEFRAME CONTEXT ===
        # Higher timeframe RSI (already scaled to 0-100)
        if 'rsi_5m' in self.current_data.columns:
            rsi_5m = row['rsi_5m'] / 100.0
            indicator_features.append(np.clip(rsi_5m, 0, 1))
        
        if 'rsi_15m' in self.current_data.columns:
            rsi_15m = row['rsi_15m'] / 100.0
            indicator_features.append(np.clip(rsi_15m, 0, 1))
        
        # Higher timeframe trend direction (-1 = down, +1 = up)
        if 'trend_5m' in self.current_data.columns:
            indicator_features.append(float(row['trend_5m']))
        
        if 'trend_15m' in self.current_data.columns:
            indicator_features.append(float(row['trend_15m']))
        
        current_indicators = np.array(indicator_features, dtype=np.float32)
        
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
            portfolio_state,       # 7 dims
            barrier_state,         # 3 dims
            price_features,        # denoised returns + OHLC + volume (lookback * 6)
            rolling_features,      # 7 dims (3 EMA + 4 wavelet multi-scale)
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
        """Update T+2 buckets - move shares through settlement pipeline
        
        CRITICAL: Must process in order T1→T2 THEN T0→T1 to avoid losing shares!
        """
        # Check if we've moved to a new day (every ~240 minutes)
        if self.current_step > 0 and self.current_step % config.MINUTES_PER_DAY == 0:
            self.current_date_idx += 1
            
            # Move shares through settlement pipeline
            # IMPORTANT: Process in reverse order (T1→T2 first, then T0→T1)
            
            # 1. FIRST: Move T+1 shares to T+2 (sellable)
            # Shares bought on (current_date - 2) are now sellable
            buydate_for_t2 = self.current_date_idx - 2
            if buydate_for_t2 in self.t1_shares:
                self.t2_shares += self.t1_shares[buydate_for_t2]
                del self.t1_shares[buydate_for_t2]
            
            # 2. THEN: Move T+0 shares to T+1
            # Shares bought yesterday move to T+1 bucket
            buydate_for_t1 = self.current_date_idx - 1
            if buydate_for_t1 in self.t0_shares:
                self.t1_shares[buydate_for_t1] = self.t0_shares[buydate_for_t1]
                del self.t0_shares[buydate_for_t1]
    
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
        
        # === TRADE VALUE THRESHOLD ===
        # Don't trade if value < 1% of portfolio (prevents spam)
        MIN_TRADE_PCT = 0.01  # 1%
        proposed_trade_value = abs(shares_delta) * current_price
        if proposed_trade_value < portfolio_value * MIN_TRADE_PCT:
            return 0  # Trade too small, skip
        
        # Vietnam stock market: Must trade in lots of 100 shares
        LOT_SIZE = 100
        
        # Round to nearest lot (floor for safety)
        shares_delta_lots = (shares_delta // LOT_SIZE) * LOT_SIZE
        
        # Minimum trade is 1 lot (100 shares)
        if abs(shares_delta_lots) < LOT_SIZE:
            return 0  # Position close enough to target
        
        # Execute BUY or SELL to reach target
        if shares_delta_lots > 0:  # Need to BUY
            # Check if we have enough cash
            cost = shares_delta_lots * current_price * (1 + self.transaction_cost)
            
            if cost <= self.balance:
                # Can afford full rebalance
                shares_to_buy = shares_delta_lots
            else:
                # Can only afford partial - round down to lot size
                max_shares = int(self.balance / (current_price * (1 + self.transaction_cost)))
                shares_to_buy = (max_shares // LOT_SIZE) * LOT_SIZE
            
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
        
        elif shares_delta_lots < 0:  # Need to SELL
            shares_to_sell = abs(shares_delta_lots)  # Already rounded to lot size
            
            # T+2 rule: Can only sell settled shares
            if self.use_t_plus:
                max_sellable = self.t2_shares
            else:
                max_sellable = self.total_shares
            
            # Round max_sellable down to lot size and take minimum
            max_sellable_lots = (max_sellable // LOT_SIZE) * LOT_SIZE
            shares_to_sell = min(shares_to_sell, max_sellable_lots)
            
            if shares_to_sell > 0:
                proceeds = shares_to_sell * current_price * (1 - self.transaction_cost)
                self.balance += proceeds
                self.total_shares -= shares_to_sell
                
                # Update T+2 bucket only if T+2 is enabled
                if self.use_t_plus:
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
