# 📚 RAG Document Q&A System

An intelligent Question-Answering system using Retrieval Augmented Generation (RAG) that allows users to upload PDF documents and ask questions in natural language.

![Python](https://img.shields.io/badge/Python-3.9+-blue.svg)
![Streamlit](https://img.shields.io/badge/Streamlit-1.30+-red.svg)
![License](https://img.shields.io/badge/License-MIT-green.svg)

## ✨ Features

- 📄 **Multi-PDF Upload** - Process multiple PDF documents simultaneously
- 🤖 **AI-Powered Q&A** - Get accurate answers using advanced LLMs
- 🔍 **Semantic Search** - Find information based on meaning, not just keywords
- 📚 **Source Citations** - Every answer shows which document it came from
- 🌐 **Bilingual Support** - Works with English and Tamil (தமிழ்)
- 💬 **Chat Interface** - Conversational Q&A with chat history
- 📊 **Analytics Dashboard** - Track usage and document statistics
- 🎯 **High Accuracy** - Uses RAG to provide contextually relevant answers

## 🏗️ Architecture
User Query → Embedding → Vector Search → Context Retrieval → LLM → Answer

**Components:**
- **PDF Processor** - Extracts text from PDF files
- **Text Chunker** - Splits documents into manageable chunks
- **Embedding Generator** - Converts text to vector embeddings
- **Vector Store** - ChromaDB for fast similarity search
- **QA Chain** - Generates answers using retrieved context
- **Web Interface** - Streamlit for user interaction

## 🚀 Quick Start

### Prerequisites

- Python 3.9 or higher
- pip package manager
- Hugging Face API token (free)

### Installation

1. **Clone the repository**
```bash
git clone https://github.com/YOUR_USERNAME/rag-document-qa.git
cd rag-document-qa

Create virtual environment

bashpython -m venv venv

# Windows
venv\Scripts\activate

# Mac/Linux
source venv/bin/activate

Install dependencies

bashpip install -r requirements.txt

Setup API keys

bash# Copy example env file
cp .env.example .env

# Edit .env and add your API keys
# Get Hugging Face token from: https://huggingface.co/settings/tokens

Run the application

bashstreamlit run app.py
The app will open in your browser at http://localhost:8501
📖 Usage

Upload Documents

Click "Browse files" in the sidebar
Select one or more PDF files
Click "Process Documents"


Ask Questions

Type your question in the chat input
Press Enter to get an answer
View sources by expanding the source section


Example Questions

"What are the main topics in this document?"
"Summarize the key findings"
"What does the document say about [topic]?"



🛠️ Tech Stack
ComponentTechnologyLanguagePython 3.9+Web FrameworkStreamlitLLMHugging Face Inference APIEmbeddingsSentence TransformersVector DatabaseChromaDBPDF ProcessingPyPDFFrameworkLangChain
📁 Project Structure
rag-document-qa/
├── app.py                      # Streamlit web interface
├── rag_system.py              # Complete RAG system
├── config.py                  # Configuration settings
├── requirements.txt           # Python dependencies
├── .env.example              # Example environment variables
├── utils/
│   ├── pdf_processor.py      # PDF text extraction
│   ├── text_chunker.py       # Text chunking logic
│   ├── embeddings.py         # Embedding generation
│   ├── vector_store.py       # Vector database operations
│   ├── qa_chain.py           # Question answering chain
│   └── tamil_processor.py    # Tamil language support
├── data/                     # PDF storage (gitignored)
├── vectorstore/              # Vector embeddings (gitignored)
└── README.md
🔧 Configuration
Edit config.py to customize:

Embedding Model - Choose different embedding models
Chunk Size - Adjust text chunk size (default: 1000)
Top K Results - Number of context chunks to retrieve (default: 3)
LLM Model - Switch between different language models

🌐 Tamil Language Support
This system includes built-in support for Tamil language:

Uses multilingual embedding models
Automatic language detection
Bilingual interface (English/தமிழ்)
Works with Tamil documents

📊 Performance

Response Time: < 3 seconds average
Accuracy: High with source validation
Scalability: Handles 100+ documents
Language Support: 50+ languages

🤝 Contributing
Contributions are welcome! Please feel free to submit a Pull Request.

Fork the repository
Create your feature branch (git checkout -b feature/AmazingFeature)
Commit your changes (git commit -m 'Add some AmazingFeature')
Push to the branch (git push origin feature/AmazingFeature)
Open a Pull Request

📝 License
This project is licensed under the MIT License - see the LICENSE file for details.
👤 Author
Fathima Asra
Computer Engineering Undergraduate
University of Jaffna

📧 Email: asrafathima864@gmail.com
💼 LinkedIn: Fathima Asra
🐙 GitHub: @asra0719

🙏 Acknowledgments

LangChain for the RAG framework
Hugging Face for LLM access
Streamlit for the web interface
ChromaDB for vector storage

📚 Resources

LangChain Documentation
Streamlit Documentation
ChromaDB Documentation
Hugging Face Hub

🐛 Known Issues

Scanned PDFs (images) may not work - text-based PDFs only
Free API has rate limits - wait between requests if needed
Large documents (100+ pages) may take longer to process

🔮 Future Enhancements

 OCR support for scanned documents
 Excel/Word file support
 Voice input/output
 Multi-user authentication
 Document comparison features
 Advanced analytics
 Custom model fine-tuning


⭐ If you find this project useful, please consider giving it a star!