import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config
import chromadb
from chromadb.config import Settings
from typing import List, Dict
import os

class VectorStore:
    """Manage vector storage and retrieval using ChromaDB"""
    
    def __init__(self, collection_name: str = "documents", persist_directory: str = None):
        self.collection_name = collection_name
        self.persist_directory = persist_directory or config.VECTORSTORE_DIR
        
        # Create directory if it doesn't exist
        os.makedirs(self.persist_directory, exist_ok=True)
        
        # Initialize ChromaDB client
        self.client = chromadb.PersistentClient(
            path=self.persist_directory,
            settings=Settings(
                anonymized_telemetry=False,
                allow_reset=True
            )
        )
        
        # Get or create collection
        try:
            self.collection = self.client.get_collection(name=collection_name)
            print(f"📂 Loaded existing collection: {collection_name}")
        except:
            self.collection = self.client.create_collection(
                name=collection_name,
                metadata={"hnsw:space": "cosine"}
            )
            print(f"📂 Created new collection: {collection_name}")
    
    def add_documents(self, chunks: List[Dict], embeddings: List[List[float]]):
        """
        Add documents to the vector store
        
        Args:
            chunks: List of chunk dictionaries with 'text' and 'metadata'
            embeddings: List of embedding vectors
        """
        if not chunks or not embeddings:
            print("⚠️  No chunks or embeddings to add")
            return
        
        if len(chunks) != len(embeddings):
            raise ValueError(f"Mismatch: {len(chunks)} chunks but {len(embeddings)} embeddings")
        
        print(f"💾 Adding {len(chunks)} documents to vector store...")
        
        # Prepare data
        ids = [f"doc_{i}" for i in range(len(chunks))]
        documents = [chunk["text"] for chunk in chunks]
        metadatas = [chunk["metadata"] for chunk in chunks]
        
        # Add to ChromaDB
        self.collection.add(
            ids=ids,
            documents=documents,
            embeddings=embeddings,
            metadatas=metadatas
        )
        
        print(f"   ✅ Documents added successfully!\n")
    
    def query(self, query_text: str, query_embedding: List[float], n_results: int = 3) -> Dict:
        """
        Query the vector store
        
        Args:
            query_text: The query text (for display)
            query_embedding: The query embedding vector
            n_results: Number of results to return
            
        Returns:
            Dictionary with query results
        """
        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=n_results
        )
        
        return {
            "documents": results["documents"][0],
            "metadatas": results["metadatas"][0],
            "distances": results["distances"][0]
        }
    
    def get_collection_stats(self) -> Dict:
        """Get statistics about the collection"""
        count = self.collection.count()
        return {
            "name": self.collection_name,
            "document_count": count
        }
    
    def delete_collection(self):
        """Delete the entire collection"""
        self.client.delete_collection(name=self.collection_name)
        print(f"🗑️  Deleted collection: {self.collection_name}")
    
    def reset_collection(self):
        """Reset the collection (delete and recreate)"""
        try:
            self.client.delete_collection(name=self.collection_name)
        except:
            pass
        
        self.collection = self.client.create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"}
        )
        print(f"🔄 Reset collection: {self.collection_name}")


# Test function
def test_vector_store():
    """Test the vector store"""
    import sys
    sys.path.append('..')
    
    from embeddings import EmbeddingGenerator
    
    print("=" * 60)
    print("VECTOR STORE TEST")
    print("=" * 60)
    
    # Initialize
    generator = EmbeddingGenerator()
    store = VectorStore(collection_name="test_collection")
    
    # Prepare sample data
    chunks = [
        {
            "text": "Python is a high-level programming language",
            "metadata": {"source": "test1.txt", "chunk_id": 0}
        },
        {
            "text": "Machine learning is a subset of artificial intelligence",
            "metadata": {"source": "test1.txt", "chunk_id": 1}
        },
        {
            "text": "Deep learning uses neural networks for pattern recognition",
            "metadata": {"source": "test2.txt", "chunk_id": 0}
        }
    ]
    
    # Generate embeddings
    texts = [chunk["text"] for chunk in chunks]
    embeddings = generator.generate_embeddings(texts, show_progress=False)
    
    # Add to store
    store.reset_collection()
    store.add_documents(chunks, embeddings)
    
    # Query
    query = "What is artificial intelligence?"
    query_embedding = generator.generate_embedding(query)
    
    print(f"\n🔍 Query: '{query}'")
    results = store.query(query, query_embedding, n_results=2)
    
    print(f"\n📊 Results:")
    for i, (doc, metadata, distance) in enumerate(zip(
        results["documents"],
        results["metadatas"],
        results["distances"]
    ), 1):
        print(f"\n   Result {i}:")
        print(f"   Text: {doc}")
        print(f"   Source: {metadata['source']}")
        print(f"   Distance: {distance:.3f}")
    
    # Stats
    stats = store.get_collection_stats()
    print(f"\n📈 Collection Stats: {stats}")
    
    # Cleanup
    store.delete_collection()
    print(f"\n✅ Test complete!")


if __name__ == "__main__":
    test_vector_store()