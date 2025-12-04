"""
Symbol Embedding Module
Learnable embeddings to represent different stock symbols
"""
import torch
import torch.nn as nn
from typing import Dict
import config


class SymbolEmbedding(nn.Module):
    """
    Embedding layer that maps stock symbols to dense vectors
    This allows the agent to learn symbol-specific patterns
    """
    
    def __init__(self, num_symbols: int = config.NUM_SYMBOLS, 
                 embedding_dim: int = config.EMBEDDING_DIM):
        """
        Args:
            num_symbols: Number of unique stock symbols
            embedding_dim: Dimension of embedding vectors
        """
        super().__init__()
        self.num_symbols = num_symbols
        self.embedding_dim = embedding_dim
        
        # Learnable embedding table
        self.embedding = nn.Embedding(num_symbols, embedding_dim)
        
        # Initialize with small random values
        nn.init.normal_(self.embedding.weight, mean=0.0, std=0.1)
    
    def forward(self, symbol_idx: torch.Tensor) -> torch.Tensor:
        """
        Get embedding for a symbol index
        
        Args:
            symbol_idx: Tensor of symbol indices [batch_size] or scalar
            
        Returns:
            Embedding vectors [batch_size, embedding_dim] or [embedding_dim]
        """
        return self.embedding(symbol_idx)
    
    def get_all_embeddings(self) -> torch.Tensor:
        """
        Get embeddings for all symbols
        
        Returns:
            Tensor of shape [num_symbols, embedding_dim]
        """
        indices = torch.arange(self.num_symbols)
        return self.embedding(indices)
    
    def get_embedding_dict(self) -> Dict[str, torch.Tensor]:
        """
        Get embeddings as a dictionary {symbol: embedding}
        
        Returns:
            Dictionary mapping symbol names to embedding vectors
        """
        embeddings = self.get_all_embeddings()
        return {
            symbol: embeddings[idx].detach()
            for symbol, idx in config.SYMBOL_TO_IDX.items()
        }


if __name__ == '__main__':
    # Test the embedding
    embed = SymbolEmbedding()
    
    # Test single symbol
    symbol_idx = torch.tensor(0)  # CTG
    emb = embed(symbol_idx)
    print(f"Embedding shape: {emb.shape}")
    print(f"Embedding for CTG: {emb}")
    
    # Test all symbols
    all_emb = embed.get_all_embeddings()
    print(f"\nAll embeddings shape: {all_emb.shape}")
    
    # Test embedding dict
    emb_dict = embed.get_embedding_dict()
    print(f"\nEmbedding dict keys: {list(emb_dict.keys())}")
