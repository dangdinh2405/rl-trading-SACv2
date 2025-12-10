"""
Technical Indicators Module
Calculates various technical indicators for trading signals
"""
import numpy as np
import pandas as pd
from typing import Dict


def calculate_sma(prices: pd.Series, period: int) -> pd.Series:
    """Simple Moving Average"""
    return prices.rolling(window=period).mean()


def calculate_ema(prices: pd.Series, period: int) -> pd.Series:
    """Exponential Moving Average"""
    return prices.ewm(span=period, adjust=False).mean()


def calculate_rsi(prices: pd.Series, period: int = 14) -> pd.Series:
    """Relative Strength Index"""
    delta = prices.diff()
    gain = (delta.where(delta > 0, 0)).rolling(window=period).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=period).mean()
    
    rs = gain / loss
    rsi = 100 - (100 / (1 + rs))
    return rsi


def calculate_macd(prices: pd.Series, fast: int = 12, slow: int = 26, signal: int = 9) -> Dict[str, pd.Series]:
    """MACD (Moving Average Convergence Divergence)"""
    ema_fast = calculate_ema(prices, fast)
    ema_slow = calculate_ema(prices, slow)
    
    macd_line = ema_fast - ema_slow
    signal_line = calculate_ema(macd_line, signal)
    histogram = macd_line - signal_line
    
    return {
        'macd': macd_line,
        'signal': signal_line,
        'histogram': histogram
    }


def calculate_bollinger_bands(prices: pd.Series, period: int = 20, std_dev: float = 2.0) -> Dict[str, pd.Series]:
    """Bollinger Bands with %B indicator"""
    sma = calculate_sma(prices, period)
    std = prices.rolling(window=period).std()
    
    upper_band = sma + (std * std_dev)
    lower_band = sma - (std * std_dev)
    
    # %B = (Price - Lower Band) / (Upper Band - Lower Band)
    # Returns 0 at lower band, 1 at upper band
    bb_percent_b = (prices - lower_band) / (upper_band - lower_band + 1e-8)
    
    return {
        'bb_upper': upper_band,
        'bb_middle': sma,
        'bb_lower': lower_band,
        'bb_percent_b': bb_percent_b  # Already in [0, 1] range
    }


def calculate_ppo(prices: pd.Series, fast: int = 12, slow: int = 26, signal: int = 9) -> Dict[str, pd.Series]:
    """
    PPO (Percentage Price Oscillator) - Normalized version of MACD
    PPO = ((EMA_fast - EMA_slow) / EMA_slow) * 100
    
    Benefits over MACD:
    - Scale-independent (percentage-based)
    - Comparable across different price levels
    - Better for normalization in RL
    """
    ema_fast = calculate_ema(prices, fast)
    ema_slow = calculate_ema(prices, slow)
    
    # PPO line (percentage difference)
    ppo_line = ((ema_fast - ema_slow) / (ema_slow + 1e-8)) * 100
    signal_line = calculate_ema(ppo_line, signal)
    histogram = ppo_line - signal_line
    
    return {
        'ppo': ppo_line,           # Typically in [-5, 5] range
        'ppo_signal': signal_line,
        'ppo_histogram': histogram
    }


def calculate_obv(close: pd.Series, volume: pd.Series) -> pd.Series:
    """On-Balance Volume"""
    obv = np.zeros(len(close))
    obv[0] = volume.iloc[0]
    
    for i in range(1, len(close)):
        if close.iloc[i] > close.iloc[i-1]:
            obv[i] = obv[i-1] + volume.iloc[i]
        elif close.iloc[i] < close.iloc[i-1]:
            obv[i] = obv[i-1] - volume.iloc[i]
        else:
            obv[i] = obv[i-1]
    
    return pd.Series(obv, index=close.index)


def calculate_roc(prices: pd.Series, period: int = 10) -> pd.Series:
    """Rate of Change"""
    roc = ((prices - prices.shift(period)) / prices.shift(period)) * 100
    return roc


def calculate_vwap(high: pd.Series, low: pd.Series, close: pd.Series, 
                   volume: pd.Series, period: int = 20) -> pd.Series:
    """
    VWAP (Volume Weighted Average Price)
    
    Rolling VWAP calculation suitable for intraday trading.
    VWAP = Cumulative(Typical_Price * Volume) / Cumulative(Volume)
    
    Args:
        high, low, close: Price series
        volume: Volume series
        period: Rolling window (default 20 for intraday)
        
    Returns:
        VWAP series
    """
    # Typical price = (High + Low + Close) / 3
    typical_price = (high + low + close) / 3
    
    # Volume-weighted typical price
    vwtp = typical_price * volume
    
    # Rolling VWAP
    vwap = vwtp.rolling(window=period).sum() / (volume.rolling(window=period).sum() + 1e-8)
    
    return vwap


def resample_to_higher_timeframe(df: pd.DataFrame, period: int) -> pd.DataFrame:
    """
    Resample minute data to higher timeframe.
    
    Args:
        df: DataFrame with OHLCV data (must have 'time' column)
        period: Number of minutes to aggregate (e.g., 5 for 5-min bars)
        
    Returns:
        Resampled DataFrame
    """
    # Group into period-minute windows
    df = df.copy()
    df['group'] = df.index // period
    
    resampled = df.groupby('group').agg({
        'open': 'first',
        'high': 'max',
        'low': 'min',
        'close': 'last',
        'volume': 'sum'
    })
    
    return resampled


def add_all_indicators(df: pd.DataFrame, config: dict) -> pd.DataFrame:
    """
    Add all technical indicators to the dataframe
    
    Args:
        df: DataFrame with OHLCV data
        config: Configuration dict with indicator periods
        
    Returns:
        DataFrame with additional indicator columns
    """
    df = df.copy()
    
    # Simple Moving Averages
    for period in config.get('sma', [5, 10, 20, 50]):
        df[f'sma_{period}'] = calculate_sma(df['close'], period)
    
    # Exponential Moving Averages
    for period in config.get('ema', [5, 10, 20]):
        df[f'ema_{period}'] = calculate_ema(df['close'], period)
    
    # RSI
    rsi_period = config.get('rsi', 14)
    df['rsi'] = calculate_rsi(df['close'], rsi_period)
    
    # MACD (keep for backward compatibility)
    macd_params = config.get('macd', (12, 26, 9))
    macd_dict = calculate_macd(df['close'], *macd_params)
    df['macd'] = macd_dict['macd']
    df['macd_signal'] = macd_dict['signal']
    df['macd_histogram'] = macd_dict['histogram']
    
    # PPO (Percentage Price Oscillator) - Better than MACD for RL
    ppo_dict = calculate_ppo(df['close'], *macd_params)
    df['ppo'] = ppo_dict['ppo']
    df['ppo_signal'] = ppo_dict['ppo_signal']
    df['ppo_histogram'] = ppo_dict['ppo_histogram']
    
    # Bollinger Bands with %B
    bb_params = config.get('bb', (20, 2))
    bb_dict = calculate_bollinger_bands(df['close'], *bb_params)
    df['bb_upper'] = bb_dict['bb_upper']
    df['bb_middle'] = bb_dict['bb_middle']
    df['bb_lower'] = bb_dict['bb_lower']
    df['bb_percent_b'] = bb_dict['bb_percent_b']  # Already in [0, 1]
    
    # On-Balance Volume
    df['obv'] = calculate_obv(df['close'], df['volume'])
    
    # Rate of Change
    df['roc'] = calculate_roc(df['close'], 10)
    
    # Volume MA
    df['volume_ma'] = calculate_sma(df['volume'], 20)
    
    # VWAP (Volume Weighted Average Price)
    df['vwap'] = calculate_vwap(df['high'], df['low'], df['close'], df['volume'], period=20)
    
    # === MULTI-TIMEFRAME INDICATORS ===
    # RSI on aggregated timeframes (simulated by longer periods)
    df['rsi_5m'] = calculate_rsi(df['close'], period=14*5)   # ~5 min equivalent
    df['rsi_15m'] = calculate_rsi(df['close'], period=14*15) # ~15 min equivalent
    
    # SMA on higher timeframes
    df['sma_5m'] = calculate_sma(df['close'], period=5*5)    # 25 bars ≈ 5m x 5
    df['sma_15m'] = calculate_sma(df['close'], period=15*5)  # 75 bars ≈ 15m x 5
    
    # Trend direction (higher timeframe)
    df['trend_5m'] = np.where(df['close'] > df['sma_5m'], 1, -1)
    df['trend_15m'] = np.where(df['close'] > df['sma_15m'], 1, -1)
    
    return df
