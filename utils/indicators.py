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
    """Bollinger Bands"""
    sma = calculate_sma(prices, period)
    std = prices.rolling(window=period).std()
    
    upper_band = sma + (std * std_dev)
    lower_band = sma - (std * std_dev)
    
    return {
        'bb_upper': upper_band,
        'bb_middle': sma,
        'bb_lower': lower_band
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
    
    # MACD
    macd_params = config.get('macd', (12, 26, 9))
    macd_dict = calculate_macd(df['close'], *macd_params)
    df['macd'] = macd_dict['macd']
    df['macd_signal'] = macd_dict['signal']
    df['macd_histogram'] = macd_dict['histogram']
    
    # Bollinger Bands
    bb_params = config.get('bb', (20, 2))
    bb_dict = calculate_bollinger_bands(df['close'], *bb_params)
    df['bb_upper'] = bb_dict['bb_upper']
    df['bb_middle'] = bb_dict['bb_middle']
    df['bb_lower'] = bb_dict['bb_lower']
    
    # On-Balance Volume
    df['obv'] = calculate_obv(df['close'], df['volume'])
    
    # Rate of Change
    df['roc'] = calculate_roc(df['close'], 10)
    
    # Volume MA
    df['volume_ma'] = calculate_sma(df['volume'], 20)
    
    return df
