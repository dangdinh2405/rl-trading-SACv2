"""
Data Preprocessing Module
Loads, cleans, and preprocesses stock data with technical indicators
"""
import os
import sys
import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler
import pickle
from typing import Tuple, Dict, List

# Add parent directory to path to allow imports
current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)
if parent_dir not in sys.path:
    sys.path.insert(0, parent_dir)

import config
from utils.indicators import add_all_indicators


def load_stock_data(symbol: str, data_dir: str = config.DATA_DIR) -> pd.DataFrame:
    """
    Load stock data from CSV file
    
    Args:
        symbol: Stock symbol (e.g., 'MBB')
        data_dir: Directory containing CSV files
        
    Returns:
        DataFrame with OHLCV data
    """
    file_path = os.path.join(data_dir, f'{symbol}.csv')
    
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"Data file not found: {file_path}")
    
    df = pd.read_csv(file_path)
    df['time'] = pd.to_datetime(df['time'])
    df = df.sort_values('time').reset_index(drop=True)
    
    return df


def preprocess_stock_data(df: pd.DataFrame, add_indicators: bool = True) -> pd.DataFrame:
    """
    Preprocess stock data: add indicators, handle missing values
    
    Args:
        df: Raw DataFrame with OHLCV data
        add_indicators: Whether to add technical indicators
        
    Returns:
        Preprocessed DataFrame
    """
    df = df.copy()
    print(f"  Before cleaning: {len(df)} rows")

    # Remove zero/negative prices
    ohlcv_cols = ['open', 'high', 'low', 'close']
    for col in ohlcv_cols:
        if col in df.columns:
            bad_rows = (df[col] <= 0).sum()
            if bad_rows > 0:
                print(f"  Warning: Removing {bad_rows} rows with invalid {col}")
                df = df[df[col] > 0]

    # Remove zero/negative volume
    if 'volume' in df.columns:
        bad_vol = (df['volume'] < 0).sum()
        if bad_vol > 0:
            print(f"  Warning: Removing {bad_vol} rows with negative volume")
            df = df[df['volume'] >= 0]

    # Remove NaN/Inf values in OHLCV
    import numpy as np
    for col in ohlcv_cols + ['volume']:
        if col in df.columns:
            df = df[~df[col].isna()]
            df = df[~np.isinf(df[col])]

    print(f"  After cleaning: {len(df)} rows")
    
    # Add technical indicators
    if add_indicators:
        df = add_all_indicators(df, config.INDICATOR_PERIODS)
    
    # Forward fill missing values (common in minute data)
    df = df.ffill()
    
    # Drop any remaining NaN rows (usually at the start due to indicator periods)
    df = df.dropna()
    
    # Add time features
    df['hour'] = df['time'].dt.hour
    df['minute'] = df['time'].dt.minute
    df['day_of_week'] = df['time'].dt.dayofweek
    
    return df


def normalize_features(df: pd.DataFrame, scaler: MinMaxScaler = None, 
                       fit: bool = False) -> Tuple[pd.DataFrame, MinMaxScaler]:
    """
    Normalize numerical features to [0, 1] range
    
    Args:
        df: DataFrame with features
        scaler: Existing scaler (if None, creates new one)
        fit: Whether to fit the scaler
        
    Returns:
        (Normalized DataFrame, Scaler object)
    """
    # Columns to normalize (exclude time, categorical, and PRICES!)
    # CRITICAL: Don't normalize OHLCV - it destroys price information!
    exclude_cols = ['time', 'day_of_week', 'open', 'high', 'low', 'close', 'volume']
    numeric_cols = [col for col in df.columns if col not in exclude_cols]
    
    if scaler is None:
        scaler = MinMaxScaler()
    
    df_normalized = df.copy()
    
    if fit:
        if len(numeric_cols) > 0:  # Only if there are columns to normalize
            df_normalized[numeric_cols] = scaler.fit_transform(df[numeric_cols])
    else:
        if len(numeric_cols) > 0:
            df_normalized[numeric_cols] = scaler.transform(df[numeric_cols])
    
    return df_normalized, scaler


def detect_trend_regime(df: pd.DataFrame, window: int = 20) -> pd.Series:
    """
    Detect trend regime for each row: uptrend, downtrend, or sideway
    
    Uses SMA20 slope and price position relative to SMA20
    
    Args:
        df: DataFrame with 'close' and optionally 'sma_20' columns
        window: Window for calculating trend
        
    Returns:
        Series with regime labels for each row
    """
    # Calculate SMA20 if not present
    if 'sma_20' in df.columns:
        sma20 = df['sma_20']
    else:
        sma20 = df['close'].rolling(window=window, min_periods=1).mean()
    
    # Calculate SMA slope (rate of change)
    sma_slope = sma20.pct_change(periods=window).fillna(0)
    
    # Price position relative to SMA
    price_vs_sma = (df['close'] - sma20) / (sma20 + 1e-8)
    
    # Thresholds - RELAXED for minute data
    SLOPE_THRESHOLD = 0.002  # 0.2% change over window (lower = easier to detect trend)
    PRICE_THRESHOLD = 0.005  # 0.5% above/below SMA (lower = easier to detect trend)
    
    regimes = []
    for i in range(len(df)):
        slope = sma_slope.iloc[i]
        price_pos = price_vs_sma.iloc[i]
        
        # Uptrend: positive slope AND price above SMA
        if slope > SLOPE_THRESHOLD and price_pos > PRICE_THRESHOLD:
            regimes.append('uptrend')
        # Downtrend: negative slope AND price below SMA
        elif slope < -SLOPE_THRESHOLD and price_pos < -PRICE_THRESHOLD:
            regimes.append('downtrend')
        # Sideway: everything else
        else:
            regimes.append('sideway')
    
    return pd.Series(regimes, index=df.index)


def split_data_by_regime(df: pd.DataFrame, train_ratio: float = 0.6, 
                         val_ratio: float = 0.25, segment_size: int = 480
                         ) -> Dict[str, pd.DataFrame]:
    """
    Split data chronologically for train, then by regime for val
    
    CRITICAL: Train and Val/Test are CHRONOLOGICALLY SEPARATED (no data leak!)
    
    Args:
        df: Full DataFrame with OHLCV and indicators
        train_ratio: Fraction for training (from START)
        val_ratio: Fraction for validation (from AFTER train)
        segment_size: Size of segments for regime classification (480 = 2 trading days)
        
    Returns:
        Dict with 'train', 'val_uptrend', 'val_downtrend', 'val_sideway', 'test'
    """
    n = len(df)
    train_end = int(n * train_ratio)
    val_end = int(n * (train_ratio + val_ratio))
    
    # === CHRONOLOGICAL SPLIT (NO OVERLAP!) ===
    train_df = df.iloc[:train_end].reset_index(drop=True)
    val_pool = df.iloc[train_end:val_end].reset_index(drop=True)  # Val comes AFTER train
    test_df = df.iloc[val_end:].reset_index(drop=True)  # Test comes AFTER val
    
    # === CLASSIFY VAL POOL BY REGIME ===
    val_regimes = detect_trend_regime(val_pool)
    
    # Split validation by regime
    val_uptrend = val_pool[val_regimes == 'uptrend'].reset_index(drop=True)
    val_downtrend = val_pool[val_regimes == 'downtrend'].reset_index(drop=True) 
    val_sideway = val_pool[val_regimes == 'sideway'].reset_index(drop=True)
    
    # Combine all val data for backward compatibility
    val_df = val_pool.reset_index(drop=True)
    
    return {
        'train': train_df,
        'val': val_df,  # Full val for backward compatibility
        'val_uptrend': val_uptrend,
        'val_downtrend': val_downtrend,
        'val_sideway': val_sideway,
        'test': test_df
    }


def split_data(df: pd.DataFrame, train_ratio: float = 0.7, 
               val_ratio: float = 0.15) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    [DEPRECATED] Split data chronologically into train/val/test sets
    Use split_data_by_regime() for regime-balanced validation
    
    Args:
        df: Full DataFrame
        train_ratio: Fraction for training
        val_ratio: Fraction for validation
        
    Returns:
        (train_df, val_df, test_df)
    """
    n = len(df)
    train_end = int(n * train_ratio)
    val_end = int(n * (train_ratio + val_ratio))
    
    train_df = df.iloc[:train_end].reset_index(drop=True)
    val_df = df.iloc[train_end:val_end].reset_index(drop=True)
    test_df = df.iloc[val_end:].reset_index(drop=True)
    
    return train_df, val_df, test_df


def prepare_all_stocks(symbols: List[str] = config.SYMBOLS, 
                       save_dir: str = config.PROCESSED_DIR) -> Dict[str, Dict]:
    """
    Load and preprocess all stock data with REGIME-BASED validation split
    
    Data split:
    - Train: First 60% (chronological)
    - Val: Next 25% split by regime (uptrend/downtrend/sideway)
    - Test: Last 15% (chronological)
    
    CRITICAL: Train/Val/Test are chronologically separated (no data leak!)
    
    Args:
        symbols: List of stock symbols
        save_dir: Directory to save preprocessed data
        
    Returns:
        Dictionary with preprocessed data for each symbol
    """
    os.makedirs(save_dir, exist_ok=True)
    
    all_data = {}
    scaler_dict = {}
    
    # Track regime distribution across all symbols
    total_regime_counts = {'uptrend': 0, 'downtrend': 0, 'sideway': 0}
    
    for symbol in symbols:
        print(f"\nProcessing {symbol}...")
    
        # Load raw data
        df = load_stock_data(symbol)
        print(f"  Loaded {len(df)} rows")
        
        # Preprocess
        df = preprocess_stock_data(df, add_indicators=True)
        print(f"  After preprocessing: {len(df)} rows")
        
        # Split data BY REGIME
        splits = split_data_by_regime(df, config.TRAIN_RATIO, config.VAL_RATIO)
        
        train_df = splits['train']
        val_df = splits['val']
        val_uptrend = splits['val_uptrend']
        val_downtrend = splits['val_downtrend']
        val_sideway = splits['val_sideway']
        test_df = splits['test']
        
        # Track regime counts
        total_regime_counts['uptrend'] += len(val_uptrend)
        total_regime_counts['downtrend'] += len(val_downtrend)
        total_regime_counts['sideway'] += len(val_sideway)
        
        # Normalize (fit scaler on training data only!)
        train_df_norm, scaler = normalize_features(train_df, fit=True)
        val_df_norm, _ = normalize_features(val_df, scaler=scaler, fit=False)
        val_uptrend_norm, _ = normalize_features(val_uptrend, scaler=scaler, fit=False) if len(val_uptrend) > 0 else (val_uptrend, None)
        val_downtrend_norm, _ = normalize_features(val_downtrend, scaler=scaler, fit=False) if len(val_downtrend) > 0 else (val_downtrend, None)
        val_sideway_norm, _ = normalize_features(val_sideway, scaler=scaler, fit=False) if len(val_sideway) > 0 else (val_sideway, None)
        test_df_norm, _ = normalize_features(test_df, scaler=scaler, fit=False)
        
        # Store results with regime-specific val sets
        all_data[symbol] = {
            'train': train_df_norm,
            'val': val_df_norm,
            'val_uptrend': val_uptrend_norm,
            'val_downtrend': val_downtrend_norm,
            'val_sideway': val_sideway_norm,
            'test': test_df_norm,
            # Raw versions for analysis
            'train_raw': train_df,
            'val_raw': val_df,
            'test_raw': test_df,
        }
        scaler_dict[symbol] = scaler
        
        # Save to disk
        symbol_file = os.path.join(save_dir, f'{symbol}.pkl')
        with open(symbol_file, 'wb') as f:
            pickle.dump(all_data[symbol], f)
        
        print(f"  Saved to {symbol_file}")
        print(f"  Train: {len(train_df)}")
        print(f"  Val: {len(val_df)} (uptrend: {len(val_uptrend)}, downtrend: {len(val_downtrend)}, sideway: {len(val_sideway)})")
        print(f"  Test: {len(test_df)}")
    
    # Save scalers
    scaler_file = os.path.join(save_dir, 'scalers.pkl')
    with open(scaler_file, 'wb') as f:
        pickle.dump(scaler_dict, f)
    
    # Print regime distribution summary
    print(f"\n{'='*60}")
    print("REGIME DISTRIBUTION ACROSS ALL SYMBOLS:")
    total = sum(total_regime_counts.values())
    for regime, count in total_regime_counts.items():
        pct = count / total * 100 if total > 0 else 0
        print(f"  {regime}: {count:,} rows ({pct:.1f}%)")
    print(f"{'='*60}")
    
    print(f"\nPreprocessing complete! Data saved to {save_dir}")
    return all_data


def load_processed_data(symbol: str, split: str = 'train', 
                        data_dir: str = config.PROCESSED_DIR) -> pd.DataFrame:
    """
    Load preprocessed data for a symbol
    
    Args:
        symbol: Stock symbol
        split: 'train', 'val', or 'test'
        data_dir: Directory with processed data
        
    Returns:
        Preprocessed DataFrame
    """
    file_path = os.path.join(data_dir, f'{symbol}.pkl')
    
    with open(file_path, 'rb') as f:
        data = pickle.load(f)
    
    return data[split]


if __name__ == '__main__':
    # Test preprocessing
    print("Starting preprocessing...")
    prepare_all_stocks()
