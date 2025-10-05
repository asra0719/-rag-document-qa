import streamlit as st
from rag_system import RAGSystem
import os
from datetime import datetime

# Page configuration
st.set_page_config(
    page_title="RAG Document Q&A System",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 3rem;
        color: #667eea;
        text-align: center;
        margin-bottom: 2rem;
    }
</style>
""", unsafe_allow_html=True)

# Initialize session state
if 'rag_system' not in st.session_state:
    st.session_state.rag_system = RAGSystem(collection_name="streamlit_rag")
if 'chat_history' not in st.session_state:
    st.session_state.chat_history = []
if 'documents_processed' not in st.session_state:
    st.session_state.documents_processed = False

# Title
st.markdown('<h1 class="main-header">📚 RAG Document Q&A System</h1>', unsafe_allow_html=True)
st.markdown("---")

# Sidebar
with st.sidebar:
    st.header("📁 Document Management")
    
    # File upload
    uploaded_files = st.file_uploader(
        "Upload PDF Documents",
        type=['pdf'],
        accept_multiple_files=True,
        help="Upload one or more PDF files to analyze"
    )
    
    # Process button
    if uploaded_files:
        if st.button("🚀 Process Documents", type="primary", use_container_width=True):
            with st.spinner("Processing documents..."):
                # Save uploaded files temporarily
                temp_paths = []
                for uploaded_file in uploaded_files:
                    temp_path = os.path.join("data", uploaded_file.name)
                    with open(temp_path, "wb") as f:
                        f.write(uploaded_file.getbuffer())
                    temp_paths.append(temp_path)
                
                # Reset and process
                st.session_state.rag_system.reset()
                st.session_state.rag_system.process_documents(temp_paths)
                st.session_state.documents_processed = True
                st.session_state.chat_history = []
                
                st.success(f"✅ Processed {len(uploaded_files)} document(s)!")
    
    st.markdown("---")
    
    # System stats
    if st.session_state.documents_processed:
        st.header("📊 System Stats")
        stats = st.session_state.rag_system.get_stats()
        st.metric("Documents in Database", stats['document_count'])
        st.metric("Questions Asked", len([m for m in st.session_state.chat_history if m['role'] == 'user']))
    
    st.markdown("---")
    
    # Clear button
    if st.button("🗑️ Clear All", use_container_width=True):
        st.session_state.rag_system.reset()
        st.session_state.chat_history = []
        st.session_state.documents_processed = False
        st.rerun()
    
    st.markdown("---")
    st.markdown("### ℹ️ About")
    st.info("""
    This RAG system allows you to:
    - Upload multiple PDF documents
    - Ask questions about the content
    - Get AI-powered answers with sources
    
    Built with LangChain, ChromaDB, and Streamlit
    """)

# Main content area
if not st.session_state.documents_processed:
    # Welcome screen
    st.info("👆 Upload PDF documents in the sidebar to get started!")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.markdown("### 📤 Upload")
        st.write("Add your PDF documents")
    
    with col2:
        st.markdown("### 🤖 Process")
        st.write("AI analyzes your documents")
    
    with col3:
        st.markdown("### 💬 Ask")
        st.write("Get instant answers")
    
    st.markdown("---")
    st.markdown("### 🎯 Example Questions You Can Ask:")
    st.markdown("""
    - What are the main topics in this document?
    - Summarize the key findings
    - What does the document say about [specific topic]?
    - Compare the information from different documents
    """)

else:
    # Q&A Interface
    st.header("💬 Ask Questions")
    
    # Display chat history
    for message in st.session_state.chat_history:
        with st.chat_message(message["role"]):
            st.write(message["content"])
            if message["role"] == "assistant" and "sources" in message:
                with st.expander("📚 View Sources"):
                    for source in message["sources"]:
                        st.write(f"• {source}")
    
    # Chat input
    if question := st.chat_input("Ask a question about your documents..."):
        # Add user message
        st.session_state.chat_history.append({
            "role": "user",
            "content": question
        })
        
        # Display user message
        with st.chat_message("user"):
            st.write(question)
        
        # Get answer
        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                result = st.session_state.rag_system.ask_question(question)
                
                st.write(result['answer'])
                
                # Show sources
                with st.expander("📚 View Sources"):
                    for i, (source, score) in enumerate(zip(result['sources'], result['relevance_scores']), 1):
                        st.write(f"{i}. {source} (Relevance: {score:.1%})")
                
                # Add assistant message to history
                st.session_state.chat_history.append({
                    "role": "assistant",
                    "content": result['answer'],
                    "sources": result['sources']
                })