"""
Day 2 Integration Test
Tests complete pipeline: PDF → Chunks → Embeddings → Vector Store
"""

from utils.pdf_processor import PDFProcessor
from utils.text_chunker import TextChunker
from utils.embeddings import EmbeddingGenerator
from utils.vector_store import VectorStore
import os

def main():
    print("=" * 70)
    print(" " * 15 + "DAY 2: COMPLETE PIPELINE TEST")
    print("=" * 70)
    print()
    
    # Initialize all components
    print("🚀 Initializing components...")
    pdf_processor = PDFProcessor()
    chunker = TextChunker()
    embedding_generator = EmbeddingGenerator()
    vector_store = VectorStore(collection_name="rag_documents")
    print()
    
    # Reset vector store for clean test
    vector_store.reset_collection()
    
    # Step 1: Process PDFs
    print("STEP 1: Processing PDFs")
    print("-" * 70)
    pdf_files = [f for f in os.listdir("data") if f.endswith('.pdf')]
    
    if not pdf_files:
        print("❌ No PDF files found in 'data' folder!")
        print("   Please add at least one PDF file to test")
        return
    
    pdf_paths = [os.path.join("data", f) for f in pdf_files]
    documents = pdf_processor.extract_text_from_multiple_pdfs(pdf_paths)
    
    # Step 2: Chunk documents
    print("\nSTEP 2: Chunking Documents")
    print("-" * 70)
    chunks = chunker.chunk_documents(documents)
    
    # Step 3: Generate embeddings
    print("STEP 3: Generating Embeddings")
    print("-" * 70)
    texts = [chunk["text"] for chunk in chunks]
    embeddings = embedding_generator.generate_embeddings(texts)
    
    # Step 4: Store in vector database
    print("STEP 4: Storing in Vector Database")
    print("-" * 70)
    vector_store.add_documents(chunks, embeddings)
    
    # Step 5: Test retrieval
    print("STEP 5: Testing Retrieval")
    print("-" * 70)
    
    # Ask a test question
    test_query = input("\n💬 Enter a test question about your documents: ")
    
    print(f"\n🔍 Searching for: '{test_query}'")
    query_embedding = embedding_generator.generate_embedding(test_query)
    results = vector_store.query(test_query, query_embedding, n_results=3)
    
    print(f"\n📊 Top {len(results['documents'])} Relevant Chunks:\n")
    
    for i, (doc, metadata, distance) in enumerate(zip(
        results["documents"],
        results["metadatas"],
        results["distances"]
    ), 1):
        print(f"Result {i}:")
        print(f"   Source: {metadata['source']}")
        print(f"   Relevance Score: {1 - distance:.3f}")
        print(f"   Text Preview: {doc[:200]}...")
        print()
    
    # Display stats
    stats = vector_store.get_collection_stats()
    print("=" * 70)
    print("SUMMARY")
    print("=" * 70)
    print(f"✅ Documents processed: {len(documents)}")
    print(f"✅ Total chunks created: {len(chunks)}")
    print(f"✅ Embeddings generated: {len(embeddings)}")
    print(f"✅ Stored in vector DB: {stats['document_count']} documents")
    print()
    print("🎉 Day 2 Complete! Ready for Q&A implementation tomorrow!")
    print("=" * 70)


if __name__ == "__main__":
    main()