"""
Universal Document Embedding System - Streamlit Frontend

Handles uploading, chunking, and indexing of various document types
including PDF, Code, HTML, XML, and Text.
"""

import streamlit as st
import tempfile
import os
import json
from typing import List, Dict, Any

from document_processor import DocumentProcessor, UniversalChunk
from vector_store import VectorStore

# Page configuration
st.set_page_config(
    page_title="Universal Doc Embedder",
    page_icon="🧠",
    layout="wide"
)

# Custom CSS for cleaner look
st.markdown("""
<style>
    .chunk-card {
        background-color: #f8f9fa;
        border-radius: 8px;
        padding: 16px;
        margin-bottom: 12px;
        border-left: 4px solid #4CAF50;
    }
    .chunk-header {
        font-weight: 600;
        color: #1a73e8;
        margin-bottom: 8px;
    }
    .chunk-meta {
        font-size: 0.85em;
        color: #666;
        margin-bottom: 8px;
    }
    .chunk-content {
        font-size: 0.9em;
        line-height: 1.5;
        white-space: pre-wrap;
    }
    .code-chunk { border-left-color: #2196F3; }
    .pdf-chunk { border-left-color: #FF9800; }
    .text-chunk { border-left-color: #9C27B0; }
    .stats-box {
        background-color: #e3f2fd;
        border-radius: 8px;
        padding: 16px;
        text-align: center;
    }
</style>
""", unsafe_allow_html=True)


def process_files(uploaded_files: List) -> List[UniversalChunk]:
    """Processes multiple files and returns unified chunks."""
    processor = DocumentProcessor()
    all_chunks = []
    
    for uploaded_file in uploaded_files:
        with st.spinner(f"Processing {uploaded_file.name}..."):
            ext = os.path.splitext(uploaded_file.name)[1].lower()
            
            try:
                if ext == ".pdf":
                    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
                        tmp.write(uploaded_file.read())
                        tmp_path = tmp.name
                    chunks = processor.process_pdf_file(tmp_path, original_file_name=uploaded_file.name)
                    os.remove(tmp_path)
                else:
                    content = uploaded_file.read().decode("utf-8", errors="ignore")
                    chunks = processor.process_file(uploaded_file.name, content)
                
                all_chunks.extend(chunks)
                st.toast(f"✅ {uploaded_file.name}: {len(chunks)} chunks", icon="📝")
            except Exception as e:
                st.error(f"Error processing {uploaded_file.name}: {str(e)}")
                
    return all_chunks


def display_chunk(chunk: UniversalChunk, index: int):
    """Display a single chunk in a nice card format."""
    metadata = chunk.metadata
    file_type = metadata.get("file_type", "text")
    source = metadata.get("source", "Unknown")
    
    # Determine card style based on file type
    if file_type == "pdf":
        card_class = "chunk-card pdf-chunk"
        type_emoji = "📄"
        meta_info = f"Page {metadata.get('page_number', '?')} | {metadata.get('section', 'General')}"
    elif file_type == "code/markup":
        card_class = "chunk-card code-chunk"
        type_emoji = "💻"
        meta_info = f"Language: {metadata.get('language', 'Unknown')}"
    else:
        card_class = "chunk-card text-chunk"
        type_emoji = "📝"
        meta_info = "Text Content"

    st.markdown(f"""
    <div class="{card_class}">
        <div class="chunk-header">{type_emoji} Chunk {index + 1} | {source}</div>
        <div class="chunk-meta">{meta_info}</div>
        <div class="chunk-content">{chunk.content}</div>
    </div>
    """, unsafe_allow_html=True)


def main():
    st.title("🧠 Universal Document Embedding System")
    st.markdown("Upload PDFs, Source Code, HTML, or XML to create a searchable vector database.")
    
    # Initialize components
    if "vector_store" not in st.session_state:
        try:
            st.session_state.vector_store = VectorStore()
        except Exception as e:
            st.error(f"Failed to initialize Vector Store: {str(e)}")
            st.session_state.vector_store = None

    # Tabs for different functions
    tab_ingest, tab_search = st.tabs(["📤 Ingest Documents", "🔍 Search & Retrieval"])
    
    with tab_ingest:
        col1, col2 = st.columns([1, 2])
        
        with col1:
            st.subheader("Upload Files")
            uploaded_files = st.file_uploader(
                "Choose files to index",
                type=["pdf", "py", "js", "ts", "html", "xml", "txt", "md"],
                accept_multiple_files=True,
                help="Support for PDF, Python, JS, HTML, XML, and Text"
            )
            
            if uploaded_files:
                if st.button("🚀 Process & Index", type="primary", use_container_width=True):
                    chunks = process_files(uploaded_files)
                    
                    if chunks and st.session_state.vector_store:
                        with st.spinner("🔢 Generating embeddings and indexing..."):
                            st.session_state.vector_store.add_universal_chunks(chunks)
                            st.session_state.last_processed_chunks = chunks
                            st.success(f"Successfully indexed {len(chunks)} chunks from {len(uploaded_files)} files!")
                    elif not st.session_state.vector_store:
                        st.error("Vector store not initialized. Check your Azure credentials.")

            if st.session_state.vector_store:
                stats = st.session_state.vector_store.get_stats()
                st.markdown("---")
                st.metric("Total Chunks in DB", stats["total_chunks"])
                if st.button("🗑️ Clear Vector DB", type="secondary", use_container_width=True):
                    st.session_state.vector_store.clear_all()
                    st.rerun()

        with col2:
            st.subheader("Preview Chunks")
            if "last_processed_chunks" in st.session_state and st.session_state.last_processed_chunks:
                for i, chunk in enumerate(st.session_state.last_processed_chunks[:20]):
                    display_chunk(chunk, i)
                if len(st.session_state.last_processed_chunks) > 20:
                    st.info(f"Showing first 20 of {len(st.session_state.last_processed_chunks)} chunks.")
            else:
                st.info("Upload and process files to see a preview of the chunks here.")

    with tab_search:
        st.subheader("Semantic Search")
        query = st.text_input("Enter your question or search term:", placeholder="e.g., How does the authentication logic work?")
        
        col_btn, col_k = st.columns([4, 1])
        with col_k:
            k = st.slider("Results (k)", 1, 10, 5)
        with col_btn:
            search_clicked = st.button("🔍 Search", type="primary", use_container_width=True)

        if search_clicked and query:
            if st.session_state.vector_store:
                with st.spinner("Searching..."):
                    results = st.session_state.vector_store.similarity_search(query, k=k)
                    
                    if not results:
                        st.warning("No relevant results found.")
                    else:
                        st.success(f"Found {len(results)} relevant chunks.")
                        for i, res in enumerate(results):
                            # Convert search result back to UniversalChunk for display
                            chunk = UniversalChunk(content=res["content"], metadata=res["metadata"])
                            with st.expander(f"Result {i+1}: {res['metadata'].get('source', 'Unknown')} (Distance: {res.get('score', 'N/A'):.4f})"):
                                display_chunk(chunk, i)
            else:
                st.error("Vector store not initialized.")


if __name__ == "__main__":
    main()
