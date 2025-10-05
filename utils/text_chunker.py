import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config
from langchain.text_splitter import RecursiveCharacterTextSplitter
from typing import List, Dict

class TextChunker:
    """Split text into smaller chunks for processing"""
    
    def __init__(self, chunk_size: int = None, chunk_overlap: int = None):
        self.chunk_size = chunk_size or config.CHUNK_SIZE
        self.chunk_overlap = chunk_overlap or config.CHUNK_OVERLAP
        
        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
            separators=["\n\n", "\n", ". ", " ", ""],
            length_function=len,
        )
    
    def chunk_text(self, text: str, metadata: dict = None) -> List[Dict]:
        """
        Split text into chunks with metadata
        
        Args:
            text: Text to split
            metadata: Additional metadata to attach to each chunk
            
        Returns:
            List of dictionaries with 'text' and 'metadata' keys
        """
        if not text or not text.strip():
            return []
        
        # Split the text
        chunks = self.splitter.split_text(text)
        
        # Create chunk objects with metadata
        chunk_objects = []
        for i, chunk in enumerate(chunks):
            chunk_obj = {
                "text": chunk,
                "metadata": {
                    "chunk_id": i,
                    "chunk_size": len(chunk),
                    **(metadata or {})
                }
            }
            chunk_objects.append(chunk_obj)
        
        return chunk_objects
    
    def chunk_documents(self, documents: Dict[str, str]) -> List[Dict]:
        """
        Chunk multiple documents
        
        Args:
            documents: Dictionary with filename as key and text as value
            
        Returns:
            List of all chunks from all documents
        """
        all_chunks = []
        
        print(f"\n📝 Chunking {len(documents)} document(s)...")
        
        for filename, text in documents.items():
            metadata = {"source": filename}
            chunks = self.chunk_text(text, metadata)
            all_chunks.extend(chunks)
            print(f"   ✓ {filename}: {len(chunks)} chunks")
        
        print(f"   ✅ Total chunks: {len(all_chunks)}\n")
        return all_chunks


# Test function
def test_chunker():
    """Test the text chunker"""
    chunker = TextChunker(chunk_size=200, chunk_overlap=50)
    
    # Sample text
    sample_text = """
    Artificial Intelligence is transforming the world. Machine learning is a subset of AI.
    Deep learning is a subset of machine learning. Neural networks are the foundation of deep learning.
    
    Python is the most popular language for AI. TensorFlow and PyTorch are leading frameworks.
    Natural Language Processing helps computers understand human language.
    
    Computer Vision enables machines to see and interpret images. 
    Reinforcement Learning teaches AI through trial and error.
    """
    
    chunks = chunker.chunk_text(sample_text, metadata={"source": "test.txt"})
    
    print("=" * 60)
    print("TEXT CHUNKING TEST")
    print("=" * 60)
    print(f"\nOriginal text length: {len(sample_text)} characters")
    print(f"Number of chunks: {len(chunks)}")
    print("\n" + "-" * 60)
    
    for i, chunk in enumerate(chunks, 1):
        print(f"\nChunk {i}:")
        print(f"Text: {chunk['text'][:100]}...")
        print(f"Metadata: {chunk['metadata']}")
    
    print("\n✅ Chunking test complete!")


if __name__ == "__main__":
    test_chunker()