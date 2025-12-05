"""
Market Regime Detector
Classifies market into 4 regimes: trending, sideways, volatile, low_volume
"""
import os
import sys
current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)
if parent_dir not in sys.path:
    sys.path.insert(0, parent_dir)

import numpy as np
import pandas as pd
from typing import Tuple


class RegimeDetector:
    """
    Detect market regime for context-aware trading
    
    Regimes:
    - trending: Strong directional movement (RSI>55, EMA20>EMA50, ADX>25)
    - sideways: Range-bound (ADX<20, low volatility)
    - volatile: High volatility (ATR ratio > 1.5)
    - low_volume: Insufficient liquidity (Volume < 80% of MA20)
    """
    
    def __init__(self, 
                 adx_trending_threshold: float = 25,
                 adx_sideways_threshold: float = 20,
                 volume_low_threshold: float = 0.8,
                 atr_volatile_threshold: float = 1.5):
        """
        Args:
            adx_trending_threshold: ADX above this = trending
            adx_sideways_threshold: ADX below this = sideways
            volume_low_threshold: Volume ratio below this = low volume
            atr_volatile_threshold: ATR ratio above this = volatile
        """
        self.adx_trending = adx_trending_threshold
        self.adx_sideways = adx_sideways_threshold
        self.volume_low = volume_low_threshold
        self.atr_volatile = atr_volatile_threshold
        
        # Regime mapping
        self.regime_to_idx = {
            'trending': 0,
            'sideways': 1,
            'volatile': 2,
            'low_volume': 3
        }
        self.idx_to_regime = {v: k for k, v in self.regime_to_idx.items()}
    
    def detect(self, data: pd.DataFrame, current_idx: int) -> Tuple[str, float]:
        """
        Detect current market regime
        
        Args:
            data: DataFrame with OHLCV and indicators
            current_idx: Current position in data
            
        Returns:
            regime: 'trending', 'sideways', 'volatile', or 'low_volume'
            confidence: 0-1 score of regime confidence
        """
        # Calculate features
        features = self._calculate_features(data, current_idx)
        
        # Priority order: low_volume > volatile > trending > sideways
        
        # 1. Check low volume (highest priority - avoid trading)
        if features['volume_ratio'] < self.volume_low:
            confidence = 1.0 - features['volume_ratio']  # Lower volume = higher confidence
            return 'low_volume', min(confidence, 1.0)
        
        # 2. Check volatile
        if features['atr_ratio'] > self.atr_volatile:
            confidence = (features['atr_ratio'] - 1.0) / 2.0  # Normalize
            return 'volatile', min(confidence, 1.0)
        
        # 3. Check trending
        trending_score = 0
        if features['rsi'] > 55:
            trending_score += 1
        if features['ema20'] > features['ema50']:
            trending_score += 1
        if features['adx'] > self.adx_trending:
            trending_score += 1
        
        if trending_score >= 2:  # At least 2 indicators agree
            confidence = trending_score / 3.0
            return 'trending', confidence
        
        # 4. Default: sideways
        if features['adx'] < self.adx_sideways:
            confidence = (self.adx_sideways - features['adx']) / self.adx_sideways
            return 'sideways', confidence
        
        # Weak trending or transition state -> sideways
        return 'sideways', 0.5
    
    def _calculate_features(self, data: pd.DataFrame, idx: int) -> dict:
        """Calculate features needed for regime detection"""
        current_row = data.iloc[idx]
        
        # RSI
        rsi = current_row.get('rsi', 50)
        
        # EMA comparison
        ema20 = current_row.get('ema_20', current_row['close'])
        ema50 = current_row.get('sma_50', current_row['close'])  # Use SMA50 if EMA50 not available
        
        # ADX
        adx = current_row.get('adx', 20)  # Default to sideways
        
        # Volume ratio
        volume = current_row['volume']
        volume_ma = data['volume'].iloc[max(0, idx-20):idx].mean()
        volume_ratio = volume / volume_ma if volume_ma > 0 else 1.0
        
        # ATR ratio
        atr = current_row.get('atr', 0)
        # Calculate recent ATR average
        atr_window = data.iloc[max(0, idx-20):idx].get('atr', pd.Series([atr]*20))
        atr_ma = atr_window.mean() if len(atr_window) > 0 else atr
        atr_ratio = atr / atr_ma if atr_ma > 0 else 1.0
        
        return {
            'rsi': rsi,
            'ema20': ema20,
            'ema50': ema50,
            'adx': adx,
            'volume_ratio': volume_ratio,
            'atr': atr,
            'atr_ratio': atr_ratio
        }
    
    def get_one_hot(self, regime: str) -> np.ndarray:
        """Convert regime to one-hot encoding"""
        one_hot = np.zeros(4, dtype=np.float32)
        idx = self.regime_to_idx[regime]
        one_hot[idx] = 1.0
        return one_hot
    
    def get_regime_config(self, regime: str) -> dict:
        """
        Get trading configuration for regime
        
        Returns:
            max_position: Maximum position size (0-1)
            min_hold_time: Minimum steps to hold
            trade_preference: Trading style hint
        """
        configs = {
            'trending': {
                'max_position': 0.8,
                'min_hold_time': 20,
                'trade_preference': 'momentum',
                'description': 'Strong trend - follow momentum'
            },
            'sideways': {
                'max_position': 0.4,
                'min_hold_time': 5,
                'trade_preference': 'mean_reversion',
                'description': 'Range-bound - mean reversion'
            },
            'volatile': {
                'max_position': 0.3,
                'min_hold_time': 3,
                'trade_preference': 'defensive',
                'description': 'High volatility - small positions'
            },
            'low_volume': {
                'max_position': 0.0,
                'min_hold_time': 0,
                'trade_preference': 'avoid',
                'description': 'Low liquidity - avoid trading'
            }
        }
        return configs[regime]


if __name__ == '__main__':
    # Test regime detector
    import pickle
    
    print("Testing Regime Detector...")
    
    # Load sample data
    data = pickle.load(open('../data/processed/CTG.pkl', 'rb'))
    train_data = data['train']
    
    detector = RegimeDetector()
    
    # Test on random points
    test_indices = np.random.randint(100, len(train_data)-100, size=10)
    
    print(f"\nTesting on {len(test_indices)} random points:")
    regime_counts = {'trending': 0, 'sideways': 0, 'volatile': 0, 'low_volume': 0}
    
    for idx in test_indices:
        regime, confidence = detector.detect(train_data, idx)
        regime_counts[regime] += 1
        config = detector.get_regime_config(regime)
        
        print(f"\nIndex {idx}:")
        print(f"  Regime: {regime} (confidence: {confidence:.2f})")
        print(f"  Config: {config['description']}")
        print(f"  Max position: {config['max_position']}")
    
    print(f"\nRegime distribution:")
    for regime, count in regime_counts.items():
        pct = count / len(test_indices) * 100
        print(f"  {regime}: {count} ({pct:.1f}%)")
    
    print("\n✓ Regime detector working!")
