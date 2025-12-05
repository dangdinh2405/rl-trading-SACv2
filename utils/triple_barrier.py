"""
Triple Barrier Method for Labeling and Reward Calculation
Based on Marcos López de Prado's methodology
"""
import numpy as np
from typing import Tuple, Optional


class TripleBarrier:
    """
    Triple barrier method for clean reward signals
    
    Three barriers:
    1. Profit barrier: +X% profit target
    2. Stop-loss barrier: -Y% maximum loss
    3. Time-out barrier: Maximum holding period
    
    Whichever touches first determines the label/reward
    """
    
    def __init__(self, 
                 profit_pct: float = 0.005,
                 loss_pct: float = 0.003,
                 timeout: int = 30):
        """
        Args:
            profit_pct: Profit barrier (e.g., 0.005 = 0.5%)
            loss_pct: Stop-loss barrier (e.g., 0.003 = 0.3%)
            timeout: Time barrier in steps (e.g., 30 minutes)
        """
        self.profit_barrier = profit_pct
        self.loss_barrier = loss_pct
        self.timeout = timeout
        
        # Track active positions
        self.entry_price = None
        self.entry_step = None
    
    def enter_position(self, price: float, step: int):
        """Mark entry into position"""
        self.entry_price = price
        self.entry_step = step
    
    def exit_position(self):
        """Mark exit from position"""
        self.entry_price = None
        self.entry_step = None
    
    def check_barriers(self, 
                      current_price: float, 
                      current_step: int) -> Tuple[str, Optional[float]]:
        """
        Check if any barrier is touched
        
        Args:
            current_price: Current market price
            current_step: Current timestep
            
        Returns:
            status: 'profit', 'loss', 'timeout', or 'holding'
            reward: +1.0 (profit), -1.0 (loss), 0.0 (timeout), or None (holding)
        """
        if self.entry_price is None:
            return 'no_position', None
        
        # Calculate price change
        price_change = (current_price - self.entry_price) / self.entry_price
        steps_held = current_step - self.entry_step
        
        # Check profit barrier
        if price_change >= self.profit_barrier:
            self.exit_position()
            return 'profit', +1.0
        
        # Check stop-loss barrier
        if price_change <= -self.loss_barrier:
            self.exit_position()
            return 'loss', -1.0
        
        # Check timeout barrier
        if steps_held >= self.timeout:
            self.exit_position()
            return 'timeout', 0.0
        
        # Still holding
        return 'holding', None
    
    def get_distances_to_barriers(self, current_price: float) -> Tuple[float, float]:
        """
        Get normalized distances to barriers
        Useful for state representation
        
        Returns:
            distance_to_profit: 0-1 (0 = at barrier, 1 = far away)
            distance_to_loss: 0-1 (0 = at barrier, 1 = far away)
        """
        if self.entry_price is None:
            return 1.0, 1.0  # No position
        
        price_change = (current_price - self.entry_price) / self.entry_price
        
        # Distance to profit barrier
        if price_change >= self.profit_barrier:
            dist_to_profit = 0.0
        else:
            dist_to_profit = (self.profit_barrier - price_change) / self.profit_barrier
        
        # Distance to loss barrier  
        if price_change <= -self.loss_barrier:
            dist_to_loss = 0.0
        else:
            dist_to_loss = (price_change + self.loss_barrier) / self.loss_barrier
        
        return max(0, min(1, dist_to_profit)), max(0, min(1, dist_to_loss))
    
    def has_position(self) -> bool:
        """Check if currently in position"""
        return self.entry_price is not None


def generate_labels_for_dataset(prices: np.ndarray,
                                profit_pct: float = 0.005,
                                loss_pct: float = 0.003,
                                timeout: int = 30) -> np.ndarray:
    """
    Generate triple barrier labels for entire dataset
    Useful for supervised learning
    
    Args:
        prices: Array of prices
        profit_pct: Profit barrier
        loss_pct: Stop-loss barrier
        timeout: Time barrier
        
    Returns:
        labels: Array of labels (-1: sell, 0: hold, +1: buy)
    """
    labels = []
    
    for t in range(len(prices) - timeout):
        entry_price = prices[t]
        future_prices = prices[t+1:t+timeout+1]
        
        profit_barrier = entry_price * (1 + profit_pct)
        loss_barrier = entry_price * (1 - loss_pct)
        
        # Find first barrier touch
        label = 0  # Default: timeout
        for price in future_prices:
            if price >= profit_barrier:
                label = 1  # Profit - should BUY at t
                break
            elif price <= loss_barrier:
                label = -1  # Loss - should SELL at t
                break
        
        labels.append(label)
    
    # Pad with 0s for remaining timesteps
    labels.extend([0] * timeout)
    
    return np.array(labels)


if __name__ == '__main__':
    # Test triple barrier
    print("Testing Triple Barrier Method...")
    
    # Simulate price movement
    np.random.seed(42)
    prices = 100 + np.cumsum(np.random.randn(1000) * 0.5)
    
    barrier = TripleBarrier(profit_pct=0.01, loss_pct=0.005, timeout=20)
    
    # Simulate trading
    print("\nSimulating position tracking:")
    
    # Enter position
    barrier.enter_position(prices[0], 0)
    print(f"Entered at: {prices[0]:.2f}")
    
    # Check barriers over time
    for t in range(1, min(50, len(prices))):
        status, reward = barrier.check_barriers(prices[t], t)
        
        if reward is not None:
            print(f"Step {t}: {status.upper()} - Price: {prices[t]:.2f}, Reward: {reward:+.1f}")
            break
        
        if t % 10 == 0:
            dist_profit, dist_loss = barrier.get_distances_to_barriers(prices[t])
            print(f"Step {t}: Holding - Price: {prices[t]:.2f}, "
                  f"Dist to profit: {dist_profit:.2f}, Dist to loss: {dist_loss:.2f}")
    
    # Generate labels for dataset
    print("\nGenerating labels for dataset...")
    labels = generate_labels_for_dataset(prices[:100])
    
    unique, counts = np.unique(labels, return_counts=True)
    print(f"Label distribution:")
    for label, count in zip(unique, counts):
        label_name = {-1: 'SELL', 0: 'HOLD', 1: 'BUY'}[label]
        pct = count / len(labels) * 100
        print(f"  {label_name:4s}: {count:3d} ({pct:5.1f}%)")
    
    print("\n✓ Triple barrier working!")
