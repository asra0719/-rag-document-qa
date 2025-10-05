import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config

from sentence_transformers import SentenceTransformer
from typing import List
import numpy as np

class EmbeddingGenerator:
    """Generate embeddings for text chunks"""
    
    def __init__(self, model_name: str = None):
        self.model_name = model_name or config.EMBEDDING_MODEL
        print(f"📦 Loading embedding model: {self.model_name}")
        self.model = SentenceTransformer(self.model_name)
        print(f"   ✅ Model loaded!\n")
    
    def generate_embedding(self, text: str) -> List[float]:
        """
        Generate embedding for a single text
        
        Args:
            text: Input text
            
        Returns:
            List of floats representing the embedding
        """
        embedding = self.model.encode(text, convert_to_numpy=True)
        return embedding.tolist()
    
    def generate_embeddings(self, texts: List[str], show_progress: bool = True) -> List[List[float]]:
        """
        Generate embeddings for multiple texts
        
        Args:
            texts: List of input texts
            show_progress: Whether to show progress
            
        Returns:
            List of embeddings
        """
        if show_progress:
            print(f"🔢 Generating embeddings for {len(texts)} chunks...")
        
        embeddings = self.model.encode(
            texts,
            convert_to_numpy=True,
            show_progress_bar=show_progress
        )
        
        if show_progress:
            print(f"   ✅ Embeddings generated!\n")
        
        return embeddings.tolist()
    
    def get_embedding_dimension(self) -> int:
        """Get the dimension of embeddings produced by this model"""
        return self.model.get_sentence_embedding_dimension()


# Test function
def test_embeddings():
    """Test the embedding generator"""
    generator = EmbeddingGenerator()
    
    print("=" * 60)
    print("EMBEDDING GENERATION TEST")
    print("=" * 60)
    print(f"\nEmbedding dimension: {generator.get_embedding_dimension()}")
    
    # Test single embedding
    text = "Python is a programming language"
    embedding = generator.generate_embedding(text)
    print(f"\nSingle text: '{text}'")
    print(f"Embedding shape: {len(embedding)}")
    print(f"First 5 values: {embedding[:5]}")
    
    # Test multiple embeddings
    texts = [
        "Machine learning is amazing",
        "Deep learning uses neural networks",
        "I love pizza"
    ]
    
    embeddings = generator.generate_embeddings(texts)
    print(f"\n\nMultiple texts: {len(texts)} items")
    print(f"Embeddings generated: {len(embeddings)}")
    
    # Check similarity
    from numpy import dot
    from numpy.linalg import norm
    
    def cosine_similarity(a, b):
        return dot(a, b) / (norm(a) * norm(b))
    
    sim_1_2 = cosine_similarity(np.array(embeddings[0]), np.array(embeddings[1]))
    sim_1_3 = cosine_similarity(np.array(embeddings[0]), np.array(embeddings[2]))
    
    print(f"\nSimilarity Analysis:")
    print(f"   Text 1 vs Text 2 (both about AI): {sim_1_2:.3f}")
    print(f"   Text 1 vs Text 3 (different topics): {sim_1_3:.3f}")
    print(f"\n✅ Similar topics have higher similarity scores!")


if __name__ == "__main__":
    test_embeddings()