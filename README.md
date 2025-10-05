# RAG Document Q&A System

An intelligent question-answering system using Retrieval Augmented Generation (RAG) to analyze PDF documents.

## Features

- Multi-document PDF processing
- AI-powered question answering with source citations
- Bilingual support (English & Tamil)
- Beautiful web interface built with Streamlit
- Vector similarity search using ChromaDB

## Tech Stack

- **Python 3.9+**
- **LangChain** - RAG framework
- **ChromaDB** - Vector database
- **Sentence Transformers** - Embeddings
- **Hugging Face** - LLM API
- **Streamlit** - Web interface

## Installation

1. Clone the repository:
```bash
git clone https://github.com/asra0719/rag-document-qa.git
cd rag-document-qa

Create virtual environment:

bashpython -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate

Install dependencies:

bashpip install -r requirements.txt

Setup environment variables:
Create a .env file:

HUGGINGFACE_API_KEY=your_key_here
Usage
Run the Streamlit app:
bashstreamlit run app.py

Upload PDF documents via sidebar
Click "Process Documents"
Ask questions in the chat interface
Get AI-powered answers with source citations

Project Structure
rag-document-qa/
├── app.py                 # Streamlit web interface
├── rag_system.py          # Main RAG system
├── config.py              # Configuration
├── utils/
│   ├── pdf_processor.py   # PDF text extraction
│   ├── text_chunker.py    # Text chunking
│   ├── embeddings.py      # Embedding generation
│   ├── vector_store.py    # Vector database
│   ├── qa_chain.py        # Q&A chain
│   └── tamil_processor.py # Tamil language support
├── data/                  # PDF storage (gitignored)
├── vectorstore/           # Vector DB (gitignored)
└── requirements.txt
Author
Fathima Asra
Computer Engineering Undergraduate
University of Jaffna
LinkedIn | GitHub
License
MIT License

## Step 3: Initialize Git and Push to GitHub
```bash
# Initialize git
git init

# Add all files
git add .

# Commit
git commit -m "Initial commit: RAG Document Q&A System"

# Create repository on GitHub first, then:
git remote add origin https://github.com/yourusername/rag-document-qa.git
git branch -M main
git push -u origin main