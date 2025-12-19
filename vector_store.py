"""
Vector Store Module (FAISS Edition)

Handles document embedding generation using Azure OpenAI and persistence 
using FAISS for high stability on Windows environments.
"""

import os
import pickle
from typing import List, Dict, Any, Optional

from dotenv import load_dotenv
from langchain_openai import AzureOpenAIEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document

from document_processor import UniversalChunk

load_dotenv()

class VectorStore:
    """
    Manages FAISS index and Azure OpenAI embeddings.
    """

    def __init__(self, index_path: str = "./faiss_index"):
        self.index_path = index_path
        
        # Initialize Azure OpenAI Embeddings
        self.embeddings = AzureOpenAIEmbeddings(
            azure_deployment=os.getenv("AZURE_OPENAI_EMBEDDING_DEPLOYMENT"),
            openai_api_version=os.getenv("AZURE_OPENAI_EMBEDDING_VERSION", "2023-05-15"),
            azure_endpoint=os.getenv("AZURE_OPENAI_EMBEDDING_ENDPOINT"),
            api_key=os.getenv("AZURE_OPENAI_EMBEDDING_API_KEY"),
        )
        
        # Load or initialize FAISS index
        self.vector_store = self._load_index()

    def _load_index(self) -> Optional[FAISS]:
        """Loads the FAISS index from disk if it exists."""
        if os.path.exists(self.index_path):
            try:
                return FAISS.load_local(
                    self.index_path, 
                    self.embeddings, 
                    allow_dangerous_deserialization=True
                )
            except Exception:
                return None
        return None

    def add_universal_chunks(self, chunks: List[UniversalChunk]):
        """
        Embeds and adds standardized chunks to the FAISS index.
        """
        if not chunks:
            return

        documents = [
            Document(page_content=chunk.content, metadata=chunk.metadata)
            for chunk in chunks
        ]
        
        if self.vector_store is None:
            self.vector_store = FAISS.from_documents(documents, self.embeddings)
        else:
            self.vector_store.add_documents(documents)
            
        # Save index to disk after adding
        self.vector_store.save_local(self.index_path)

    def similarity_search(self, query: str, k: int = 5) -> List[Dict[str, Any]]:
        """
        Performs a vector search for the given query.
        """
        if self.vector_store is None:
            return []
            
        results = self.vector_store.similarity_search_with_score(query, k=k)
        
        formatted_results = []
        for doc, score in results:
            formatted_results.append({
                "content": doc.page_content,
                "metadata": doc.metadata,
                "score": float(score)  # FAISS score is L2 distance (lower is better)
            })
            
        return formatted_results

    def get_stats(self) -> Dict[str, Any]:
        """Returns statistics about the vector store."""
        count = 0
        if self.vector_store:
            # Access underlying index count
            count = self.vector_store.index.ntotal
            
        return {
            "total_chunks": count,
            "engine": "FAISS"
        }

    def clear_all(self):
        """Clears all documents by removing the index directory."""
        import shutil
        if os.path.exists(self.index_path):
            shutil.rmtree(self.index_path)
        self.vector_store = None
