from rag_system import RAGSystem
import os

# Initialize the RAG system
rag = RAGSystem(collection_name="my_documents")

# Reset to start fresh
rag.reset()

# Get all PDFs from data folder
pdf_files = [f for f in os.listdir("data") if f.endswith('.pdf')]

if not pdf_files:
    print("No PDF files found in 'data' folder!")
    print("Please add at least one PDF file to continue.")
else:
    # Process your PDFs
    pdf_paths = [os.path.join("data", f) for f in pdf_files]
    print(f"Found {len(pdf_files)} PDF(s): {pdf_files}\n")
    
    # This processes your actual PDFs!
    rag.process_documents(pdf_paths)
    
    # Now ask questions about YOUR documents
    print("\n" + "="*70)
    print("ASK QUESTIONS ABOUT YOUR PDFs")
    print("="*70)
    
    while True:
        question = input("\nYour question (or 'quit' to exit): ")
        
        if question.lower() in ['quit', 'exit', 'q']:
            break
        
        if not question.strip():
            continue
        
        # Get answer from YOUR documents
        print("\nSearching your documents...")
        result = rag.ask_question(question)
        
        print("\n" + "="*70)
        print("ANSWER:")
        print("="*70)
        print(result['answer'])
        
        print(f"\nSources: {', '.join(result['sources'])}")
        print(f"Relevance: {[f'{s:.1%}' for s in result['relevance_scores']]}")