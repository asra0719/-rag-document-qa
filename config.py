"""
Configuration file for RAG Document Q&A System
"""

import os
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()

# ============================================================================
# API CONFIGURATION
# ============================================================================

# Hugging Face Configuration (Primary)
HUGGINGFACE_API_KEY = os.getenv("HUGGINGFACE_API_KEY")

# OpenAI Configuration (Optional - if you want to use it later)
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")

# Choose which LLM to use
USE_OPENAI = False  # Set to True if you want to use OpenAI instead

# ============================================================================
# MODEL CONFIGURATION
# ============================================================================

# Embedding Model (for converting text to vectors)
# This model supports 50+ languages including Tamil!
EMBEDDING_MODEL = "sentence-transformers/paraphrase-multilingual-mpnet-base-v2"

# LLM Model Configuration
if USE_OPENAI:
    LLM_MODEL = "gpt-3.5-turbo"
    LLM_TEMPERATURE = 0
else:
    LLM_MODEL = "mistralai/Mistral-7B-Instruct-v0.2"
    LLM_TEMPERATURE = 0.7

# ============================================================================
# CHUNKING CONFIGURATION
# ============================================================================

CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200
TEXT_SEPARATORS = ["\n\n", "\n", ". ", " ", ""]

# ============================================================================
# RETRIEVAL CONFIGURATION
# ============================================================================

TOP_K_RESULTS = 3
MIN_SIMILARITY_SCORE = 0.5

# ============================================================================
# PATHS CONFIGURATION - FIXED VERSION
# ============================================================================

# Get the absolute path of the project directory
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Directory to store uploaded PDF files
DATA_DIR = os.path.join(BASE_DIR, "data")

# Directory to store vector embeddings
VECTORSTORE_DIR = os.path.join(BASE_DIR, "vectorstore")

# Temporary directory for processing
TEMP_DIR = os.path.join(BASE_DIR, "temp")

# Cache directory
CACHE_DIR = os.path.join(BASE_DIR, ".cache")

# ============================================================================
# STREAMLIT CONFIGURATION
# ============================================================================

APP_TITLE = "📚 RAG Document Q&A System"
APP_DESCRIPTION = "Upload PDF documents and ask questions in natural language"
MAX_FILE_SIZE_MB = 200
SUPPORTED_FILE_TYPES = ['pdf']

# ============================================================================
# LANGUAGE CONFIGURATION
# ============================================================================

SUPPORTED_LANGUAGES = ["english", "tamil"]
DEFAULT_LANGUAGE = "english"
LANGUAGE_DETECTION_THRESHOLD = 0.5

# ============================================================================
# ADVANCED SETTINGS
# ============================================================================

ENABLE_DOCUMENT_COMPARISON = True
ENABLE_TAMIL_SUPPORT = True
ENABLE_ANALYTICS = True
ENABLE_EXPORT = True
ENABLE_EMBEDDING_CACHE = True

LOG_LEVEL = "INFO"
LOG_FILE = "rag_system.log"

# ============================================================================
# CREATE DIRECTORIES
# ============================================================================

# Create necessary directories if they don't exist
for directory in [DATA_DIR, VECTORSTORE_DIR, TEMP_DIR, CACHE_DIR]:
    try:
        os.makedirs(directory, exist_ok=True)
    except Exception as e:
        print(f"Warning: Could not create directory {directory}: {e}")

# ============================================================================
# VALIDATION
# ============================================================================

def validate_config():
    """Validate configuration settings"""
    issues = []
    
    if not USE_OPENAI and not HUGGINGFACE_API_KEY:
        issues.append("⚠️  HUGGINGFACE_API_KEY not found in .env file")
    
    if USE_OPENAI and not OPENAI_API_KEY:
        issues.append("⚠️  OPENAI_API_KEY not found in .env file")
    
    if not os.path.exists(DATA_DIR):
        issues.append(f"⚠️  {DATA_DIR} directory not found")
    
    if issues:
        print("=" * 60)
        print("CONFIGURATION ISSUES")
        print("=" * 60)
        for issue in issues:
            print(issue)
        print("\n💡 Fix these issues before running the system")
        print("=" * 60)
        return False
    else:
        print("✅ Configuration validated successfully!")
        return True

def display_config():
    """Display current configuration"""
    print("=" * 60)
    print("CURRENT CONFIGURATION")
    print("=" * 60)
    print(f"LLM Provider: {'OpenAI' if USE_OPENAI else 'Hugging Face'}")
    print(f"LLM Model: {LLM_MODEL}")
    print(f"Embedding Model: {EMBEDDING_MODEL}")
    print(f"Chunk Size: {CHUNK_SIZE}")
    print(f"Chunk Overlap: {CHUNK_OVERLAP}")
    print(f"Top K Results: {TOP_K_RESULTS}")
    print(f"Data Directory: {DATA_DIR}")
    print(f"Vector Store: {VECTORSTORE_DIR}")
    print(f"Tamil Support: {'Enabled' if ENABLE_TAMIL_SUPPORT else 'Disabled'}")
    print("=" * 60)

if __name__ == "__main__":
    display_config()
    print()
    validate_config()