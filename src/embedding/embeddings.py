"""
Embedding module for converting text to vector representations.
Uses sentence transformers for high-quality embeddings.
"""

import os
import sys
from pathlib import Path
from typing import List, Dict, Any, Optional

# Add project root to path
project_root = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(project_root))

from config.settings import EMBEDDING_CONFIG
import numpy as np

# Lazy load sentence transformers
_sentence_transformer = None


def get_sentence_transformer():
    """Lazy load sentence transformer model."""
    global _sentence_transformer
    if _sentence_transformer is None:
        try:
            from sentence_transformers import SentenceTransformer
            _sentence_transformer = SentenceTransformer(EMBEDDING_CONFIG["model_name"])
        except ImportError:
            print("Warning: sentence-transformers not installed. Using fallback.")
            _sentence_transformer = None
    return _sentence_transformer


class EmbeddingGenerator:
    """Generator for text embeddings."""
    
    def __init__(self, model_name: Optional[str] = None, dimension: Optional[int] = None):
        """
        Initialize the embedding generator.
        
        Args:
            model_name: Name of the sentence transformer model
            dimension: Embedding dimension (for validation)
        """
        self.model_name = model_name or EMBEDDING_CONFIG["model_name"]
        self.dimension = dimension or EMBEDDING_CONFIG["dimension"]
        self.model = None
    
    def load_model(self):
        """Load the sentence transformer model."""
        if self.model is None:
            self.model = get_sentence_transformer()
        return self.model
    
    def generate_embedding(self, text: str) -> List[float]:
        """
        Generate embedding for a single text.
        
        Args:
            text: Text to embed
            
        Returns:
            List of float values representing the embedding
        """
        model = self.load_model()
        
        if model is None:
            # Fallback: simple hash-based embedding
            return self._fallback_embedding(text)
        
        embedding = model.encode(text)
        return embedding.tolist()
    
    def generate_embeddings(self, texts: List[str]) -> List[List[float]]:
        """
        Generate embeddings for multiple texts.
        
        Args:
            texts: List of texts to embed
            
        Returns:
            List of embeddings
        """
        model = self.load_model()
        
        if model is None:
            # Fallback
            return [self._fallback_embedding(text) for text in texts]
        
        embeddings = model.encode(texts)
        return embeddings.tolist()
    
    def _fallback_embedding(self, text: str) -> List[float]:
        """
        Fallback embedding using hash function.
        Used when sentence-transformers is not available.
        
        Args:
            text: Text to embed
            
        Returns:
            Pseudo-embedding based on text hash
        """
        import hashlib
        
        # Generate multiple hash values for embedding dimensions
        embedding = []
        for i in range(self.dimension):
            hash_input = f"{text}:{i}"
            hash_value = hashlib.sha256(hash_input.encode()).hexdigest()
            # Convert hex to float between -1 and 1
            value = int(hash_value[:8], 16) / (16**8)
            embedding.append(value * 2 - 1)
        
        return embedding
    
    def get_embedding_dimension(self) -> int:
        """Get the embedding dimension."""
        return self.dimension


def create_embeddings(texts: List[str]) -> List[List[float]]:
    """
    Convenience function to generate embeddings.
    
    Args:
        texts: List of texts to embed
        
    Returns:
        List of embeddings
    """
    generator = EmbeddingGenerator()
    return generator.generate_embeddings(texts)


def create_embedding(text: str) -> List[float]:
    """
    Convenience function to generate a single embedding.
    
    Args:
        text: Text to embed
        
    Returns:
        Embedding as list of floats
    """
    generator = EmbeddingGenerator()
    return generator.generate_embedding(text)


if __name__ == "__main__":
    import argparse
    import json
    
    parser = argparse.ArgumentParser(description="Generate embeddings")
    parser.add_argument("text", help="Text to embed")
    parser.add_argument("--json", action="store_true", help="Output as JSON")
    
    args = parser.parse_args()
    
    embedding = create_embedding(args.text)
    
    if args.json:
        print(json.dumps(embedding))
    else:
        print(f"Embedding dimension: {len(embedding)}")
        print(f"First 5 values: {embedding[:5]}")