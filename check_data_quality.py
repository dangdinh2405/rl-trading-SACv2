"""
Debug script to check for invalid prices in processed data
"""
import pickle
import pandas as pd

print("Checking processed data for invalid prices...")

for symbol in ['CTG', 'FPT', 'MBB', 'MSN', 'POW', 'TCB', 'VCB', 'VCI', 'VHM', 'VJC']:
    try:
        data = pickle.load(open(f'data/processed/{symbol}.pkl', 'rb'))
        
        for split in ['train', 'val', 'test']:
            df = data[split]
            
            # Check for zero/negative/NaN prices
            zero_prices = (df['close'] <= 0).sum()
            nan_prices = df['close'].isna().sum()
            inf_prices = (df['close'] == float('inf')).sum()
            
            if zero_prices > 0 or nan_prices > 0 or inf_prices > 0:
                print(f"\n❌ {symbol} - {split}:")
                print(f"   Zero/negative prices: {zero_prices}")
                print(f"   NaN prices: {nan_prices}")
                print(f"   Inf prices: {inf_prices}")
                
                # Show examples
                if zero_prices > 0:
                    bad_rows = df[df['close'] <= 0]
                    print(f"   Example indices: {bad_rows.index[:5].tolist()}")
            else:
                print(f"✓ {symbol} - {split}: OK (min={df['close'].min():.2f}, max={df['close'].max():.2f})")
                
    except Exception as e:
        print(f"❌ Error loading {symbol}: {e}")

print("\n" + "="*60)
print("DIAGNOSIS")
print("="*60)
print("\nPossible causes of price = 0:")
print("1. Missing data in raw CSV")
print("2. Data preprocessing error")
print("3. Index out of bounds")
print("4. Wrong column name")
print("\nRecommended fix:")
print("- Clean data preprocessing")
print("- Forward fill missing values")
print("- Drop rows with invalid prices")
