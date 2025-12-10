"""
Agent Visualization Tool
Creates interactive chart with TradingView Lightweight Charts
Shows: Candlestick, Buy/Sell markers, Portfolio value, Statistics
"""
import os
import sys
import json
import webbrowser
from datetime import datetime, timedelta
from http.server import HTTPServer, SimpleHTTPRequestHandler
import threading

current_dir = os.path.dirname(os.path.abspath(__file__))
if current_dir not in sys.path:
    sys.path.insert(0, current_dir)

import numpy as np
import pandas as pd
from stable_baselines3 import SAC
from envs.stock_trading_env import StockTradingEnv
import config


def run_episode_and_collect_data(model, env, verbose=False):
    """Run one episode and collect all data for visualization"""
    obs, info = env.reset()
    done = False
    step = 0
    
    # Data collection
    candles = []
    trades = []
    portfolio_values = []
    actions = []
    
    # Get starting data
    symbol = info['symbol']
    start_idx = env.start_idx
    
    print(f"\n🎯 Running episode on {symbol}...")
    
    prev_shares = info['total_shares']
    
    while not done and step < config.EPISODE_LENGTH:
        # Get current candle data
        idx = start_idx + step
        row = env.current_data.iloc[idx]
        
        # Simulate timestamp (since we use minute data)
        base_time = datetime(2024, 1, 1, 9, 0, 0) + timedelta(minutes=step)
        timestamp = int(base_time.timestamp())
        
        candles.append({
            'time': timestamp,
            'open': float(row['open']),
            'high': float(row['high']),
            'low': float(row['low']),
            'close': float(row['close']),
            'volume': float(row['volume']) if 'volume' in row else 0
        })
        
        # Get action
        action, _states = model.predict(obs, deterministic=True)
        obs, reward, terminated, truncated, info = env.step(action)
        done = terminated or truncated
        
        # Portfolio value
        portfolio_values.append({
            'time': timestamp,
            'value': info['portfolio_value']
        })
        
        # Action data
        action_value = float(action[0])
        target_ratio = (action_value + 1.0) / 2.0
        actions.append({
            'time': timestamp,
            'action': action_value,
            'target_ratio': target_ratio,
            'reward': float(reward)
        })
        
        # Check for trades
        current_shares = info['total_shares']
        shares_diff = current_shares - prev_shares
        
        if shares_diff != 0:
            trade_type = 'buy' if shares_diff > 0 else 'sell'
            trades.append({
                'time': timestamp,
                'type': trade_type,
                'shares': abs(shares_diff),
                'price': info['current_price'],
                'step': step
            })
            if verbose:
                print(f"  Step {step}: {trade_type.upper()} {abs(shares_diff)} @ {info['current_price']:.2f}")
        
        prev_shares = current_shares
        step += 1
    
    # Final statistics
    stats = {
        'symbol': symbol,
        'total_steps': step,
        'initial_value': config.INITIAL_BALANCE,
        'final_value': info['portfolio_value'],
        'total_return': info['total_return'] * 100,
        'total_trades': len(trades),
        'buy_trades': len([t for t in trades if t['type'] == 'buy']),
        'sell_trades': len([t for t in trades if t['type'] == 'sell'])
    }
    
    print(f"✅ Episode complete: {stats['total_return']:+.2f}% return, {stats['total_trades']} trades")
    
    return {
        'candles': candles,
        'trades': trades,
        'portfolio': portfolio_values,
        'actions': actions,
        'stats': stats
    }


def generate_html(data, output_path='visualization/index.html'):
    """Generate HTML file with TradingView Lightweight Charts"""
    
    html_content = '''<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>RL Trading Agent Visualization</title>
    <script src="https://unpkg.com/lightweight-charts@4.1.0/dist/lightweight-charts.standalone.production.js"></script>
    <style>
        * {
            margin: 0;
            padding: 0;
            box-sizing: border-box;
        }
        body {
            font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
            background: linear-gradient(135deg, #1a1a2e 0%, #16213e 100%);
            color: #e0e0e0;
            min-height: 100vh;
        }
        .container {
            max-width: 1400px;
            margin: 0 auto;
            padding: 20px;
        }
        header {
            text-align: center;
            padding: 20px 0;
            margin-bottom: 20px;
        }
        header h1 {
            font-size: 2.5em;
            background: linear-gradient(90deg, #00d4ff, #7b2ff7);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
            margin-bottom: 10px;
        }
        header .subtitle {
            color: #888;
            font-size: 1.1em;
        }
        .stats-panel {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(150px, 1fr));
            gap: 15px;
            margin-bottom: 20px;
        }
        .stat-card {
            background: rgba(255, 255, 255, 0.05);
            border-radius: 12px;
            padding: 20px;
            text-align: center;
            border: 1px solid rgba(255, 255, 255, 0.1);
            backdrop-filter: blur(10px);
        }
        .stat-card .label {
            font-size: 0.85em;
            color: #888;
            margin-bottom: 8px;
            text-transform: uppercase;
            letter-spacing: 1px;
        }
        .stat-card .value {
            font-size: 1.8em;
            font-weight: bold;
        }
        .stat-card .value.positive { color: #00c853; }
        .stat-card .value.negative { color: #ff5252; }
        .stat-card .value.neutral { color: #00d4ff; }
        .chart-container {
            background: rgba(255, 255, 255, 0.03);
            border-radius: 16px;
            padding: 20px;
            margin-bottom: 20px;
            border: 1px solid rgba(255, 255, 255, 0.1);
        }
        .chart-title {
            font-size: 1.2em;
            margin-bottom: 15px;
            color: #fff;
            display: flex;
            align-items: center;
            gap: 10px;
        }
        .chart-title::before {
            content: '';
            width: 4px;
            height: 20px;
            background: linear-gradient(180deg, #00d4ff, #7b2ff7);
            border-radius: 2px;
        }
        #priceChart, #portfolioChart {
            width: 100%;
            height: 400px;
            border-radius: 8px;
            overflow: hidden;
        }
        #portfolioChart {
            height: 200px;
        }
        .legend {
            display: flex;
            gap: 20px;
            margin-top: 15px;
            justify-content: center;
        }
        .legend-item {
            display: flex;
            align-items: center;
            gap: 8px;
            font-size: 0.9em;
        }
        .legend-dot {
            width: 12px;
            height: 12px;
            border-radius: 50%;
        }
        .legend-dot.buy { background: #00c853; }
        .legend-dot.sell { background: #ff5252; }
        .trades-table {
            width: 100%;
            border-collapse: collapse;
            margin-top: 15px;
        }
        .trades-table th, .trades-table td {
            padding: 12px;
            text-align: left;
            border-bottom: 1px solid rgba(255, 255, 255, 0.1);
        }
        .trades-table th {
            background: rgba(255, 255, 255, 0.05);
            font-weight: 600;
            text-transform: uppercase;
            font-size: 0.85em;
            letter-spacing: 1px;
        }
        .trade-type {
            padding: 4px 12px;
            border-radius: 20px;
            font-size: 0.85em;
            font-weight: 600;
        }
        .trade-type.buy { background: rgba(0, 200, 83, 0.2); color: #00c853; }
        .trade-type.sell { background: rgba(255, 82, 82, 0.2); color: #ff5252; }
        footer {
            text-align: center;
            padding: 30px;
            color: #666;
            font-size: 0.9em;
        }
    </style>
</head>
<body>
    <div class="container">
        <header>
            <h1>🤖 RL Trading Agent</h1>
            <p class="subtitle">TradingView Visualization - ''' + data['stats']['symbol'] + '''</p>
        </header>
        
        <div class="stats-panel">
            <div class="stat-card">
                <div class="label">Symbol</div>
                <div class="value neutral">''' + data['stats']['symbol'] + '''</div>
            </div>
            <div class="stat-card">
                <div class="label">Total Return</div>
                <div class="value ''' + ('positive' if data['stats']['total_return'] >= 0 else 'negative') + '''">
                    ''' + f"{data['stats']['total_return']:+.2f}%" + '''
                </div>
            </div>
            <div class="stat-card">
                <div class="label">Initial Value</div>
                <div class="value neutral">''' + f"{data['stats']['initial_value']:,.0f}" + '''</div>
            </div>
            <div class="stat-card">
                <div class="label">Final Value</div>
                <div class="value ''' + ('positive' if data['stats']['final_value'] >= data['stats']['initial_value'] else 'negative') + '''">
                    ''' + f"{data['stats']['final_value']:,.0f}" + '''
                </div>
            </div>
            <div class="stat-card">
                <div class="label">Total Trades</div>
                <div class="value neutral">''' + str(data['stats']['total_trades']) + '''</div>
            </div>
            <div class="stat-card">
                <div class="label">Buy / Sell</div>
                <div class="value neutral">''' + f"{data['stats']['buy_trades']} / {data['stats']['sell_trades']}" + '''</div>
            </div>
        </div>
        
        <div class="chart-container">
            <div class="chart-title">Price Chart with Trade Markers</div>
            <div id="priceChart"></div>
            <div class="legend">
                <div class="legend-item">
                    <div class="legend-dot buy"></div>
                    <span>Buy</span>
                </div>
                <div class="legend-item">
                    <div class="legend-dot sell"></div>
                    <span>Sell</span>
                </div>
            </div>
        </div>
        
        <div class="chart-container">
            <div class="chart-title">Portfolio Value</div>
            <div id="portfolioChart"></div>
        </div>
        
        <div class="chart-container">
            <div class="chart-title">Trade History</div>
            <table class="trades-table">
                <thead>
                    <tr>
                        <th>Step</th>
                        <th>Type</th>
                        <th>Shares</th>
                        <th>Price</th>
                        <th>Value</th>
                    </tr>
                </thead>
                <tbody id="tradesBody">
                </tbody>
            </table>
        </div>
        
        <footer>
            Generated by RL Trading Agent Visualization Tool
        </footer>
    </div>
    
    <script>
        // Data from Python
        const candleData = ''' + json.dumps(data['candles']) + ''';
        const trades = ''' + json.dumps(data['trades']) + ''';
        const portfolioData = ''' + json.dumps(data['portfolio']) + ''';
        
        // Create Price Chart
        const priceContainer = document.getElementById('priceChart');
        const priceChart = LightweightCharts.createChart(priceContainer, {
            layout: {
                background: { type: 'solid', color: 'transparent' },
                textColor: '#d1d4dc',
            },
            grid: {
                vertLines: { color: 'rgba(42, 46, 57, 0.5)' },
                horzLines: { color: 'rgba(42, 46, 57, 0.5)' },
            },
            rightPriceScale: {
                borderColor: 'rgba(197, 203, 206, 0.3)',
            },
            timeScale: {
                borderColor: 'rgba(197, 203, 206, 0.3)',
                timeVisible: true,
            },
            crosshair: {
                mode: LightweightCharts.CrosshairMode.Normal,
            },
        });
        
        // Add candlestick series
        const candleSeries = priceChart.addCandlestickSeries({
            upColor: '#00c853',
            downColor: '#ff5252',
            borderUpColor: '#00c853',
            borderDownColor: '#ff5252',
            wickUpColor: '#00c853',
            wickDownColor: '#ff5252',
        });
        candleSeries.setData(candleData);
        
        // Add markers for trades
        const markers = trades.map(trade => ({
            time: trade.time,
            position: trade.type === 'buy' ? 'belowBar' : 'aboveBar',
            color: trade.type === 'buy' ? '#00c853' : '#ff5252',
            shape: trade.type === 'buy' ? 'arrowUp' : 'arrowDown',
            text: trade.type.toUpperCase() + ' ' + trade.shares,
        }));
        candleSeries.setMarkers(markers);
        
        // Create Portfolio Chart
        const portfolioContainer = document.getElementById('portfolioChart');
        const portfolioChart = LightweightCharts.createChart(portfolioContainer, {
            layout: {
                background: { type: 'solid', color: 'transparent' },
                textColor: '#d1d4dc',
            },
            grid: {
                vertLines: { color: 'rgba(42, 46, 57, 0.5)' },
                horzLines: { color: 'rgba(42, 46, 57, 0.5)' },
            },
            rightPriceScale: {
                borderColor: 'rgba(197, 203, 206, 0.3)',
            },
            timeScale: {
                borderColor: 'rgba(197, 203, 206, 0.3)',
                timeVisible: true,
            },
        });
        
        // Add area series for portfolio
        const portfolioSeries = portfolioChart.addAreaSeries({
            lineColor: '#00d4ff',
            topColor: 'rgba(0, 212, 255, 0.4)',
            bottomColor: 'rgba(0, 212, 255, 0.0)',
            lineWidth: 2,
        });
        portfolioSeries.setData(portfolioData.map(p => ({ time: p.time, value: p.value })));
        
        // Sync charts
        priceChart.timeScale().subscribeVisibleTimeRangeChange(() => {
            const timeRange = priceChart.timeScale().getVisibleRange();
            if (timeRange) {
                portfolioChart.timeScale().setVisibleRange(timeRange);
            }
        });
        
        // Populate trades table
        const tradesBody = document.getElementById('tradesBody');
        trades.forEach(trade => {
            const row = document.createElement('tr');
            row.innerHTML = `
                <td>${trade.step}</td>
                <td><span class="trade-type ${trade.type}">${trade.type.toUpperCase()}</span></td>
                <td>${trade.shares.toLocaleString()}</td>
                <td>${trade.price.toFixed(2)}</td>
                <td>${(trade.shares * trade.price).toLocaleString()}</td>
            `;
            tradesBody.appendChild(row);
        });
        
        // Fit content
        priceChart.timeScale().fitContent();
        portfolioChart.timeScale().fitContent();
        
        // Resize handler
        window.addEventListener('resize', () => {
            priceChart.applyOptions({ width: priceContainer.clientWidth });
            portfolioChart.applyOptions({ width: portfolioContainer.clientWidth });
        });
    </script>
</body>
</html>'''
    
    # Create directory if not exists
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    
    with open(output_path, 'w', encoding='utf-8') as f:
        f.write(html_content)
    
    print(f"✅ HTML generated: {output_path}")
    return output_path


def visualize_agent(model_path=None, symbol=None, open_browser=True):
    """Main function to visualize agent trading"""
    
    print("=" * 60)
    print("🎨 RL TRADING AGENT VISUALIZATION")
    print("=" * 60)
    
    # Auto-find model
    if model_path is None:
        import glob
        checkpoints = glob.glob('models/checkpoints/best_model.zip')
        if checkpoints:
            model_path = max(checkpoints, key=os.path.getctime)
            print(f"✓ Found model: {model_path}")
        else:
            print("✗ No model found! Train first.")
            return
    
    # Load model
    try:
        model = SAC.load(model_path)
        print(f"✓ Model loaded")
    except Exception as e:
        print(f"✗ Failed to load model: {e}")
        return
    
    # Create environment
    env = StockTradingEnv(data_split='val', symbol=symbol)
    
    # Run episode and collect data
    data = run_episode_and_collect_data(model, env, verbose=True)
    
    # Generate HTML
    html_path = generate_html(data, 'visualization/index.html')
    
    # Open in browser
    if open_browser:
        abs_path = os.path.abspath(html_path)
        webbrowser.open(f'file://{abs_path}')
        print(f"\n🌐 Opened in browser: {abs_path}")
    
    return data


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description='Visualize RL Trading Agent')
    parser.add_argument('--model', type=str, default=None, help='Path to model')
    parser.add_argument('--symbol', type=str, default=None, help='Stock symbol')
    parser.add_argument('--no-browser', action='store_true', help='Do not open browser')
    
    args = parser.parse_args()
    visualize_agent(args.model, args.symbol, not args.no_browser)
