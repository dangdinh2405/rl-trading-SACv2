import numpy as np
from envs.stock_trading_env import StockTradingEnv

def run_random(env, n_episodes=20):
    rewards = []
    for _ in range(n_episodes):
        obs, _ = env.reset()
        done = False
        total_r = 0
        while not done:
            action = env.action_space.sample()
            obs, reward, done, truncated, info = env.step(action)
            total_r += reward
        rewards.append(total_r)
    print("Random mean reward:", np.mean(rewards), "+/-", np.std(rewards))

def main():
    env = StockTradingEnv(data_split='train', symbol='FPT')
    run_random(env)

if __name__ == '__main__':
    main()