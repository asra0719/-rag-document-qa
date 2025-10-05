"""
Complete RAG System
Combines all components into one easy-to-use class
"""

from utils.pdf_processor import PDFProcessor
from utils.text_chunker import TextChunker
from utils.embeddings import EmbeddingGenerator
from utils.vector_store import VectorStore
from utils.qa_chain import QAChain
from typing import List, Dict
import os

class RAGSystem:
    """Complete RAG system for document Q&A"""
    
    def __init__(self, collection_name: str = "rag_documents"):
        print("🚀 Initializing RAG System...")
        self.pdf_processor = PDFProcessor()
        self.chunker = TextChunker()
        self.embedding_generator = EmbeddingGenerator()
        self.vector_store = VectorStore(collection_name=collection_name)
        self.qa_chain = QAChain()
        print("✅ RAG System ready!\n")
    
    def process_documents(self, pdf_paths: List[str]):
        """
        Process PDF documents and add to vector store
        
        Args:
            pdf_paths: List of paths to PDF files
        """
        print("📄 Processing documents...")
        
        # Extract text from PDFs
        documents = self.pdf_processor.extract_text_from_multiple_pdfs(pdf_paths)
        
        if not documents:
            print("❌ No documents processed")
            return
        
        # Chunk documents
        chunks = self.chunker.chunk_documents(documents)
        
        # Generate embeddings
        texts = [chunk["text"] for chunk in chunks]
        embeddings = self.embedding_generator.generate_embeddings(texts)
        
        # Store in vector database
        self.vector_store.add_documents(chunks, embeddings)
        
        print("✅ Documents processed and stored!\n")
    
    def ask_question(self, question: str, n_results: int = 3) -> Dict:
        """
        Ask a question about the documents
        
        Args:
            question: The question to ask
            n_results: Number of context chunks to retrieve
            
        Returns:
            Dictionary with answer and metadata
        """
        # Generate query embedding
        query_embedding = self.embedding_generator.generate_embedding(question)
        
        # Retrieve relevant chunks
        results = self.vector_store.query(question, query_embedding, n_results)
        
        # Generate answer
        answer_result = self.qa_chain.answer_question(
            question,
            results["documents"],
            results["metadatas"]
        )
        
        # Add relevance scores
        answer_result["relevance_scores"] = [
            1 - dist for dist in results["distances"]
        ]
        
        return answer_result
    
    def get_stats(self) -> Dict:
        """Get system statistics"""
        return self.vector_store.get_collection_stats()
    
    def reset(self):
        """Reset the vector store"""
        self.vector_store.reset_collection()
        print("🔄 System reset complete")


# Test function
def test_rag_system():
    """Test the complete RAG system"""
    print("=" * 70)
    print(" " * 20 + "COMPLETE RAG SYSTEM TEST")
    print("=" * 70)
    print()
    
    # Initialize system
    rag = RAGSystem(collection_name="test_rag")
    rag.reset()
    
    # Check for PDFs
    pdf_files = [f for f in os.listdir("data") if f.endswith('.pdf')]
    
    if not pdf_files:
        print("❌ No PDF files found!")
        print("   Add PDFs to 'data' folder to test")
        return
    
    # Process documents
    pdf_paths = [os.path.join("data", f) for f in pdf_files]
    rag.process_documents(pdf_paths)
    
    # Interactive Q&A
    print("\n" + "=" * 70)
    print("INTERACTIVE Q&A (Type 'quit' to exit)")
    print("=" * 70)
    
    while True:
        question = input("\n💬 Your question: ")
        
        if question.lower() in ['quit', 'exit', 'q']:
            break
        
        if not question.strip():
            continue
        
        print("\n🤔 Thinking...")
        result = rag.ask_question(question)
        
        print("\n" + "=" * 70)
        print("📝 ANSWER:")
        print("=" * 70)
        print(result['answer'])
        
        print("\n📚 SOURCES:")
        for source in result['sources']:
            print(f"   • {source}")
        
        print(f"\n📊 Context chunks used: {result['context_used']}")
        print(f"📈 Relevance scores: {[f'{score:.2f}' for score in result['relevance_scores']]}")
    
    # Show stats
    stats = rag.get_stats()
    print("\n" + "=" * 70)
    print("SYSTEM STATISTICS")
    print("=" * 70)
    print(f"Collection: {stats['name']}")
    print(f"Total documents: {stats['document_count']}")
    
    print("\n🎉 RAG System test complete!")


if __name__ == "__main__":
    test_rag_system()