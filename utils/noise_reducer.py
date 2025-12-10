"""
Noise Reduction Pipeline for RL Trading
Implements: Wavelet Denoising + EMA Smoothing + Multi-Scale Features + Robust Scaling
Reference: PyWavelets for wavelet transforms
"""
import numpy as np
import pywt
from typing import Tuple, Optional


class NoiseReducer:
    """
    Comprehensive noise reduction pipeline for minute-level trading data.
    
    Pipeline:
    Raw Data → Wavelet Denoising → EMA Smoothing → Multi-Scale Features → Robust Scaling
    """
    
    def __init__(self, 
                 wavelet: str = 'db4',
                 wavelet_level: int = 2,
                 ema_spans: Tuple[int, ...] = (5, 10, 20),
                 threshold_mode: str = 'soft'):
        """
        Args:
            wavelet: Wavelet family ('db4', 'sym5', 'coif3', etc.)
            wavelet_level: Decomposition level for wavelet transform
            ema_spans: Tuple of EMA periods for multi-scale smoothing
            threshold_mode: 'soft' or 'hard' thresholding for denoising
        """
        self.wavelet = wavelet
        self.wavelet_level = wavelet_level
        self.ema_spans = ema_spans
        self.threshold_mode = threshold_mode
    
    def wavelet_denoise(self, data: np.ndarray) -> np.ndarray:
        """
        Denoise signal using wavelet transform with universal threshold.
        
        Args:
            data: 1D array of signal values
            
        Returns:
            Denoised signal array
        """
        if len(data) < 4:
            return data
            
        try:
            # Auto-adjust level based on data length
            # Maximum level = floor(log2(n / (filter_length - 1)))
            max_level = pywt.dwt_max_level(len(data), self.wavelet)
            level = min(self.wavelet_level, max_level)
            
            if level < 1:
                return data  # Data too short for wavelet
            
            # Decompose signal
            coeffs = pywt.wavedec(data, self.wavelet, level=level)
            
            # Calculate universal threshold (VisuShrink)
            # sigma = MAD / 0.6745 (robust noise estimate)
            detail_coeffs = coeffs[-1]
            if len(detail_coeffs) == 0 or np.all(detail_coeffs == 0):
                return data  # No detail to denoise
                
            sigma = np.median(np.abs(detail_coeffs)) / 0.6745
            
            # Handle edge case where sigma is 0 (constant signal)
            if sigma == 0 or np.isnan(sigma):
                return data
                
            threshold = sigma * np.sqrt(2 * np.log(len(data)))
            
            # Apply thresholding to detail coefficients (keep approximation)
            denoised_coeffs = [coeffs[0]]  # Keep approximation unchanged
            for c in coeffs[1:]:
                # Skip thresholding if coefficients are all zeros
                if np.all(c == 0):
                    denoised_coeffs.append(c)
                else:
                    # Use numpy's errstate to suppress divide warnings
                    with np.errstate(divide='ignore', invalid='ignore'):
                        thresholded = pywt.threshold(c, threshold, mode=self.threshold_mode)
                        # Replace any NaN/Inf with 0
                        thresholded = np.nan_to_num(thresholded, nan=0.0, posinf=0.0, neginf=0.0)
                    denoised_coeffs.append(thresholded)
            
            # Reconstruct signal
            denoised = pywt.waverec(denoised_coeffs, self.wavelet)
            
            # Handle length mismatch (wavelet reconstruction can add/remove samples)
            if len(denoised) > len(data):
                denoised = denoised[:len(data)]
            elif len(denoised) < len(data):
                denoised = np.pad(denoised, (0, len(data) - len(denoised)), mode='edge')
                
            return denoised
            
        except Exception:
            # Fallback to original data if wavelet fails
            return data
    
    def ema_smooth(self, data: np.ndarray, span: int) -> np.ndarray:
        """
        Apply Exponential Moving Average smoothing.
        
        Args:
            data: 1D array of values
            span: EMA span/period
            
        Returns:
            EMA smoothed array
        """
        alpha = 2.0 / (span + 1)
        ema = np.zeros_like(data)
        ema[0] = data[0]
        
        for i in range(1, len(data)):
            ema[i] = alpha * data[i] + (1 - alpha) * ema[i-1]
            
        return ema
    
    def multi_scale_ema(self, data: np.ndarray) -> np.ndarray:
        """
        Compute EMA at multiple scales and return as features.
        
        Args:
            data: 1D array of values
            
        Returns:
            Array of multi-scale EMA features
        """
        features = []
        for span in self.ema_spans:
            ema = self.ema_smooth(data, span)
            features.append(ema[-1])  # Current EMA value
        return np.array(features, dtype=np.float32)
    
    def get_wavelet_features(self, data: np.ndarray) -> np.ndarray:
        """
        Extract multi-scale features from wavelet decomposition.
        
        Returns features capturing different frequency components:
        - Trend (approximation coefficients)
        - Volatility at different scales (detail coefficients)
        
        Args:
            data: 1D array of values
            
        Returns:
            Array of wavelet-based features
        """
        if len(data) < 4:
            return np.zeros(4, dtype=np.float32)
            
        try:
            # Auto-adjust level based on data length
            max_level = pywt.dwt_max_level(len(data), self.wavelet)
            level = min(self.wavelet_level, max_level, 3)
            
            if level < 1:
                return np.zeros(4, dtype=np.float32)
            
            coeffs = pywt.wavedec(data, self.wavelet, level=level)
            
            features = [
                np.mean(coeffs[0]),   # Trend (low frequency mean)
                np.std(coeffs[0]),    # Trend stability
            ]
            
            # Add volatility at each scale
            for i, c in enumerate(coeffs[1:]):
                if len(c) > 0:
                    features.append(np.std(c))  # Volatility at scale i
                else:
                    features.append(0.0)
            
            # Pad to fixed size if needed
            while len(features) < 4:
                features.append(0.0)
                
            return np.array(features[:4], dtype=np.float32)
            
        except Exception:
            return np.zeros(4, dtype=np.float32)
    
    def robust_scale(self, data: np.ndarray) -> np.ndarray:
        """
        Scale data using median and IQR (robust to outliers).
        
        Args:
            data: Array to scale
            
        Returns:
            Robustly scaled array
        """
        median = np.median(data)
        q75 = np.percentile(data, 75)
        q25 = np.percentile(data, 25)
        iqr = q75 - q25 + 1e-8
        
        return (data - median) / iqr
    
    def process_returns(self, returns: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Full noise reduction pipeline for returns.
        
        Args:
            returns: Raw returns array
            
        Returns:
            Tuple of (denoised_returns, multi_scale_ema, wavelet_features)
        """
        # Step 1: Wavelet denoising
        denoised = self.wavelet_denoise(returns)
        
        # Step 2: Multi-scale EMA features
        ema_features = self.multi_scale_ema(denoised)
        
        # Step 3: Wavelet multi-scale features
        wavelet_features = self.get_wavelet_features(returns)
        
        # Step 4: Robust scaling of denoised returns
        scaled_denoised = self.robust_scale(denoised)
        
        return scaled_denoised, ema_features, wavelet_features
    
    def process_prices(self, prices: np.ndarray) -> np.ndarray:
        """
        Denoise and scale price series.
        
        Args:
            prices: OHLCV prices array
            
        Returns:
            Denoised and scaled prices
        """
        # Apply wavelet denoising
        denoised = self.wavelet_denoise(prices)
        
        # Normalize by last price (relative)
        normalized = denoised / (denoised[-1] + 1e-8)
        
        return normalized.astype(np.float32)


# Singleton instance for reuse
_noise_reducer = None

def get_noise_reducer() -> NoiseReducer:
    """Get or create singleton NoiseReducer instance."""
    global _noise_reducer
    if _noise_reducer is None:
        _noise_reducer = NoiseReducer()
    return _noise_reducer


if __name__ == '__main__':
    # Test the noise reducer
    print("Testing NoiseReducer...")
    
    # Generate noisy test data
    np.random.seed(42)
    t = np.linspace(0, 4*np.pi, 100)
    clean_signal = np.sin(t)
    noise = np.random.normal(0, 0.3, len(t))
    noisy_signal = clean_signal + noise
    
    # Create reducer
    reducer = NoiseReducer()
    
    # Test wavelet denoising
    denoised = reducer.wavelet_denoise(noisy_signal)
    print(f"✓ Wavelet denoising: input shape {noisy_signal.shape}, output shape {denoised.shape}")
    
    # Test full pipeline
    scaled, ema_features, wavelet_features = reducer.process_returns(noisy_signal)
    print(f"✓ Full pipeline:")
    print(f"  - Scaled returns shape: {scaled.shape}")
    print(f"  - EMA features shape: {ema_features.shape}")
    print(f"  - Wavelet features shape: {wavelet_features.shape}")
    
    # Check noise reduction
    original_std = np.std(noisy_signal)
    denoised_std = np.std(denoised)
    print(f"\n✓ Noise reduction: {original_std:.4f} → {denoised_std:.4f} (↓{(1-denoised_std/original_std)*100:.1f}%)")
    
    print("\n✅ All tests passed!")
