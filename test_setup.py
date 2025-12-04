"""
Quick test script to verify installation and setup
"""
import sys
import importlib

def check_imports():
    """Check if all required packages are installed"""
    print("Checking required packages...")
    
    packages = [
        'numpy',
        'pandas',
        'torch',
        'stable_baselines3',
        'gymnasium',
        'sklearn',
        'matplotlib',
        'ta'
    ]
    
    missing = []
    for package in packages:
        try:
            importlib.import_module(package)
            print(f"  ✓ {package}")
        except ImportError:
            print(f"  ✗ {package} - NOT FOUND")
            missing.append(package)
    
    if missing:
        print(f"\n⚠️  Missing packages: {', '.join(missing)}")
        print("Run: pip install -r requirements.txt")
        return False
    else:
        print("\n✓ All packages installed!")
        return True


def check_data_files():
    """Check if data files exist"""
    import os
    import config
    
    print("\nChecking data files...")
    
    if not os.path.exists(config.DATA_DIR):
        print(f"  ✗ Data directory not found: {config.DATA_DIR}")
        return False
    
    missing_files = []
    for symbol in config.SYMBOLS:
        file_path = os.path.join(config.DATA_DIR, f'{symbol}.csv')
        if os.path.exists(file_path):
            print(f"  ✓ {symbol}.csv")
        else:
            print(f"  ✗ {symbol}.csv - NOT FOUND")
            missing_files.append(symbol)
    
    if missing_files:
        print(f"\n⚠️  Missing data files for: {', '.join(missing_files)}")
        return False
    else:
        print(f"\n✓ All {len(config.SYMBOLS)} data files found!")
        return True


def test_preprocessing():
    """Test data preprocessing on one symbol"""
    print("\nTesting preprocessing (MBB sample)...")
    
    try:
        from utils.preprocessing import load_stock_data, preprocess_stock_data
        import config
        
        df = load_stock_data('MBB')
        print(f"  ✓ Loaded {len(df)} rows")
        
        df_processed = preprocess_stock_data(df)
        print(f"  ✓ Preprocessed: {len(df_processed)} rows, {len(df_processed.columns)} columns")
        
        print(f"    Columns: {list(df_processed.columns[:10])}...")
        return True
        
    except Exception as e:
        print(f"  ✗ Error: {e}")
        return False


def test_environment():
    """Test environment creation"""
    print("\nTesting environment creation...")
    
    try:
        # First check if processed data exists
        import os
        import config
        
        processed_exists = os.path.exists(os.path.join(config.PROCESSED_DIR, 'MBB.pkl'))
        
        if not processed_exists:
            print("  ⚠️  Preprocessed data not found")
            print("     Run: python utils/preprocessing.py")
            return False
        
        from envs.stock_trading_env import StockTradingEnv
        
        env = StockTradingEnv(data_split='train', symbol='MBB')
        print(f"  ✓ Environment created")
        
        obs, info = env.reset()
        print(f"  ✓ Reset successful")
        print(f"    Observation shape: {obs.shape}")
        print(f"    Trading symbol: {info['symbol']}")
        
        action = env.action_space.sample()
        obs, reward, term, trunc, info = env.step(action)
        print(f"  ✓ Step successful")
        print(f"    Reward: {reward:.4f}")
        
        return True
        
    except Exception as e:
        print(f"  ✗ Error: {e}")
        import traceback
        traceback.print_exc()
        return False


def main():
    print("="*60)
    print(" SAC v2 RL Trading System - Setup Verification")
    print("="*60)
    
    all_passed = True
    
    # 1. Check imports
    if not check_imports():
        all_passed = False
    
    # 2. Check data files
    if not check_data_files():
        all_passed = False
    
    # 3. Test preprocessing
    if not test_preprocessing():
        all_passed = False
    
    # 4. Test environment
    if not test_environment():
        all_passed = False
    
    print("\n" + "="*60)
    if all_passed:
        print("✅ ALL TESTS PASSED!")
        print("\nNext steps:")
        print("1. Preprocess all data: python utils/preprocessing.py")
        print("2. Start training: python train.py --test-mode")
        print("3. Monitor training: tensorboard --logdir=models/logs/")
    else:
        print("⚠️  SOME TESTS FAILED")
        print("\nPlease fix the issues above before proceeding.")
    print("="*60)


if __name__ == '__main__':
    main()
