"""
Evaluation and Backtesting Script
Evaluate trained model performance on test data
"""
import os
import argparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from stable_baselines3 import SAC
from stable_baselines3.common.monitor import Monitor  # ← ADD THIS
from typing import List, Dict

import config
from envs.stock_trading_env import StockTradingEnv


def evaluate_model(model_path: str, 
                   symbols: List[str] = config.SYMBOLS,
                   data_split: str = 'test',
                   n_episodes: int = 10) -> Dict:
    """
    Evaluate model performance on multiple episodes
    
    Args:
        model_path: Path to trained model
        symbols: List of symbols to evaluate
        data_split: 'train', 'val', or 'test'
        n_episodes: Number of episodes per symbol
        
    Returns:
        Dictionary with evaluation results
    """
    print(f"Loading model from: {model_path}")
    model = SAC.load(model_path)
    
    results = {
        'per_symbol': {},
        'overall': {}
    }
    
    all_returns = []
    all_sharpe_ratios = []
    
    for symbol in symbols:
        print(f"\nEvaluating {symbol}...")
        
        # Create environment with Monitor wrapper
        env = StockTradingEnv(data_split=data_split, symbol=symbol)
        env = Monitor(env)  # ← Wrap with Monitor
        
        episode_returns = []
        episode_values = []
        
        for ep in range(n_episodes):
            obs, info = env.reset()
            episode_reward = 0
            done = False
            
            values = [info['portfolio_value']]
            
            while not done:
                action, _states = model.predict(obs, deterministic=True)
                obs, reward, terminated, truncated, info = env.step(action)
                episode_reward += reward
                values.append(info['portfolio_value'])
                done = terminated or truncated
            
            final_return = (values[-1] - values[0]) / values[0]
            episode_returns.append(final_return)
            episode_values.append(values)
            
            print(f"  Episode {ep+1}/{n_episodes}: Return = {final_return*100:.2f}%")
        
        # Calculate metrics
        mean_return = np.mean(episode_returns)
        std_return = np.std(episode_returns)
        sharpe_ratio = (mean_return / std_return * np.sqrt(252)) if std_return > 0 else 0
        
        results['per_symbol'][symbol] = {
            'mean_return': mean_return,
            'std_return': std_return,
            'sharpe_ratio': sharpe_ratio,
            'episode_returns': episode_returns,
            'episode_values': episode_values
        }
        
        all_returns.extend(episode_returns)
        all_sharpe_ratios.append(sharpe_ratio)
        
        print(f"  {symbol} Results:")
        print(f"    Mean Return: {mean_return*100:.2f}%")
        print(f"    Std Return: {std_return*100:.2f}%")
        print(f"    Sharpe Ratio: {sharpe_ratio:.2f}")
    
    # Overall statistics
    results['overall'] = {
        'mean_return': np.mean(all_returns),
        'median_return': np.median(all_returns),
        'std_return': np.std(all_returns),
        'mean_sharpe': np.mean(all_sharpe_ratios),
        'win_rate': np.sum(np.array(all_returns) > 0) / len(all_returns)
    }
    
    print("\n" + "="*50)
    print("Overall Results:")
    print(f"  Mean Return: {results['overall']['mean_return']*100:.2f}%")
    print(f"  Median Return: {results['overall']['median_return']*100:.2f}%")
    print(f"  Std Return: {results['overall']['std_return']*100:.2f}%")
    print(f"  Mean Sharpe Ratio: {results['overall']['mean_sharpe']:.2f}")
    print(f"  Win Rate: {results['overall']['win_rate']*100:.1f}%")
    print("="*50)
    
    return results


def plot_results(results: Dict, save_dir: str = 'results'):
    """Plot evaluation results"""
    os.makedirs(save_dir, exist_ok=True)
    
    # 1. Per-symbol bar chart
    fig, ax = plt.subplots(figsize=(12, 6))
    symbols = list(results['per_symbol'].keys())
    returns = [results['per_symbol'][s]['mean_return'] * 100 for s in symbols]
    
    colors = ['green' if r > 0 else 'red' for r in returns]
    ax.bar(symbols, returns, color=colors, alpha=0.7)
    ax.axhline(y=0, color='black', linestyle='-', linewidth=0.5)
    ax.set_xlabel('Symbol')
    ax.set_ylabel('Mean Return (%)')
    ax.set_title('Mean Return by Symbol')
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, 'returns_by_symbol.png'), dpi=300)
    print(f"Saved: {save_dir}/returns_by_symbol.png")
    
    # 2. Sharpe ratios
    fig, ax = plt.subplots(figsize=(12, 6))
    sharpe_ratios = [results['per_symbol'][s]['sharpe_ratio'] for s in symbols]
    
    ax.bar(symbols, sharpe_ratios, color='blue', alpha=0.7)
    ax.axhline(y=0, color='black', linestyle='-', linewidth=0.5)
    ax.set_xlabel('Symbol')
    ax.set_ylabel('Sharpe Ratio')
    ax.set_title('Sharpe Ratio by Symbol')
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, 'sharpe_by_symbol.png'), dpi=300)
    print(f"Saved: {save_dir}/sharpe_by_symbol.png")
    
    # 3. Returns distribution
    fig, ax = plt.subplots(figsize=(10, 6))
    all_returns = []
    for symbol in symbols:
        all_returns.extend(results['per_symbol'][symbol]['episode_returns'])
    
    ax.hist(np.array(all_returns) * 100, bins=30, alpha=0.7, edgecolor='black')
    ax.axvline(x=0, color='red', linestyle='--', linewidth=2, label='Break-even')
    ax.set_xlabel('Return (%)')
    ax.set_ylabel('Frequency')
    ax.set_title('Distribution of Episode Returns')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, 'returns_distribution.png'), dpi=300)
    print(f"Saved: {save_dir}/returns_distribution.png")
    
    plt.close('all')


def main():
    parser = argparse.ArgumentParser(description='Evaluate trained SAC agent')
    parser.add_argument('--model', type=str, default=None,
                       help='Path to model file (default: best_model.zip)')
    parser.add_argument('--split', type=str, default='test', choices=['train', 'val', 'test'],
                       help='Data split to evaluate on')
    parser.add_argument('--n-episodes', type=int, default=10,
                       help='Number of episodes per symbol')
    parser.add_argument('--symbols', nargs='+', default=config.SYMBOLS,
                       help='Symbols to evaluate (default: all)')
    parser.add_argument('--plot', action='store_true', default=True,
                       help='Generate plots')
    
    args = parser.parse_args()
    
    # Default model path
    if args.model is None:
        args.model = os.path.join(config.CHECKPOINT_DIR, 'best_model.zip')
    
    if not os.path.exists(args.model):
        print(f"Error: Model file not found: {args.model}")
        print(f"Available models in {config.CHECKPOINT_DIR}:")
        if os.path.exists(config.CHECKPOINT_DIR):
            for f in os.listdir(config.CHECKPOINT_DIR):
                if f.endswith('.zip'):
                    print(f"  - {f}")
        return
    
    # Evaluate
    results = evaluate_model(
        model_path=args.model,
        symbols=args.symbols,
        data_split=args.split,
        n_episodes=args.n_episodes
    )
    
    # Plot
    if args.plot:
        print("\nGenerating plots...")
        plot_results(results)
    
    print("\nEvaluation complete!")


if __name__ == '__main__':
    main()
