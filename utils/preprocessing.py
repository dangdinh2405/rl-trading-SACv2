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


def split_data(df: pd.DataFrame, train_ratio: float = 0.7, 
               val_ratio: float = 0.15) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Split data chronologically into train/val/test sets
    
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
    Load and preprocess all stock data, save to disk
    
    Args:
        symbols: List of stock symbols
        save_dir: Directory to save preprocessed data
        
    Returns:
        Dictionary with preprocessed data for each symbol
    """
    os.makedirs(save_dir, exist_ok=True)
    
    all_data = {}
    scaler_dict = {}
    
    for symbol in symbols:
        print(f"Processing {symbol}...")
    
        # Load raw data
        df = load_stock_data(symbol)
        print(f"  Loaded {len(df)} rows")
        
        # Preprocess
        df = preprocess_stock_data(df, add_indicators=True)
        print(f"  After preprocessing: {len(df)} rows")
        
        # Split data
        train_df, val_df, test_df = split_data(df, config.TRAIN_RATIO, config.VAL_RATIO)
        
        # Normalize (fit scaler on training data only)
        train_df_norm, scaler = normalize_features(train_df, fit=True)
        val_df_norm, _ = normalize_features(val_df, scaler=scaler, fit=False)
        test_df_norm, _ = normalize_features(test_df, scaler=scaler, fit=False)
        
        # Store results
        all_data[symbol] = {
            'train': train_df_norm,
            'val': val_df_norm,
            'test': test_df_norm,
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
        print(f"  Train: {len(train_df)}, Val: {len(val_df)}, Test: {len(test_df)}")
    
    # Save scalers
    scaler_file = os.path.join(save_dir, 'scalers.pkl')
    with open(scaler_file, 'wb') as f:
        pickle.dump(scaler_dict, f)
    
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
