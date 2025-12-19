"""
FAISS Vector Store for Document Embeddings

Handles:
- Embedding generation using OpenAI text-embedding-3-small
- FAISS index creation and persistence
- Similarity search with configurable top-k
- Add/update documents

Designed to be swappable with other vector DBs later.
"""

import os
import json
import pickle
from pathlib import Path
from typing import List, Dict, Optional
from dotenv import load_dotenv
from openai import OpenAI

import faiss
import numpy as np

load_dotenv()

# Initialize OpenAI client
client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

# Embedding configuration
EMBEDDING_MODEL = "text-embedding-3-small"
EMBEDDING_DIM = 1536  # Dimension for text-embedding-3-small


class FAISSStore:
    """
    FAISS-based vector store for document chunks.
    
    Usage:
        store = FAISSStore("my_index")
        store.add_documents(chunks)  # chunks from EnhancedChunker.to_vectordb_format()
        results = store.search("What is the total?", k=5)
    """
    
    def __init__(
        self,
        index_path: str = "faiss_index",
        embedding_model: str = EMBEDDING_MODEL,
        verbose: bool = True
    ):
        """
        Initialize FAISS store.
        
        Args:
            index_path: Directory to store/load the index
            embedding_model: OpenAI embedding model to use
            verbose: Print progress messages
        """
        self.index_path = Path(index_path)
        self.embedding_model = embedding_model
        self.verbose = verbose
        
        # FAISS index (L2 distance)
        self.index: Optional[faiss.IndexFlatL2] = None
        
        # Document metadata storage (FAISS only stores vectors)
        self.documents: List[Dict] = []
        
        # Try to load existing index
        if self.index_path.exists():
            self._load()
    
    def add_documents(self, chunks: List[Dict], batch_size: int = 100) -> None:
        """
        Add document chunks to the vector store.
        
        Args:
            chunks: List of chunks from EnhancedChunker.to_vectordb_format()
                   Each chunk has {"text": str, "metadata": dict}
            batch_size: Number of chunks to embed in one API call
        """
        if not chunks:
            return
        
        if self.verbose:
            print(f"\n{'='*60}")
            print("📦 FAISS STORE - Adding Documents")
            print(f"{'='*60}")
            print(f"   Chunks to add: {len(chunks)}")
            print(f"   Embedding model: {self.embedding_model}")
        
        # Extract texts for embedding
        texts = [chunk["text"] for chunk in chunks]
        
        # Generate embeddings in batches
        if self.verbose:
            print(f"\n🔢 Generating embeddings...")
        
        all_embeddings = []
        for i in range(0, len(texts), batch_size):
            batch = texts[i:i + batch_size]
            batch_embeddings = self._get_embeddings(batch)
            all_embeddings.extend(batch_embeddings)
            
            if self.verbose:
                print(f"   Batch {i // batch_size + 1}: {len(batch)} chunks embedded")
        
        # Convert to numpy array
        embeddings_array = np.array(all_embeddings, dtype=np.float32)
        
        # Initialize or add to index
        if self.index is None:
            if self.verbose:
                print(f"\n📊 Creating new FAISS index (dim={EMBEDDING_DIM})...")
            self.index = faiss.IndexFlatL2(EMBEDDING_DIM)
        
        # Add vectors to index
        self.index.add(embeddings_array)
        
        # Store document metadata
        self.documents.extend(chunks)
        
        if self.verbose:
            print(f"   ✅ Added {len(chunks)} vectors to index")
            print(f"   Total vectors in index: {self.index.ntotal}")
        
        # Auto-save
        self._save()
    
    def search(self, query: str, k: int = 5) -> List[Dict]:
        """
        Search for similar documents.
        
        Args:
            query: Search query string
            k: Number of results to return
            
        Returns:
            List of chunks with added "score" field (lower = more similar)
        """
        if self.index is None or self.index.ntotal == 0:
            if self.verbose:
                print("⚠️  Index is empty, no results to return")
            return []
        
        # Adjust k if we have fewer documents
        k = min(k, self.index.ntotal)
        
        if self.verbose:
            print(f"\n🔍 FAISS Search: '{query[:50]}...' (top-{k})")
        
        # Generate query embedding
        query_embedding = self._get_embeddings([query])[0]
        query_array = np.array([query_embedding], dtype=np.float32)
        
        # Search
        distances, indices = self.index.search(query_array, k)
        
        # Build results with scores
        results = []
        for i, (dist, idx) in enumerate(zip(distances[0], indices[0])):
            if idx < len(self.documents):
                result = self.documents[idx].copy()
                result["score"] = float(dist)  # L2 distance (lower = better)
                result["rank"] = i + 1
                results.append(result)
        
        if self.verbose:
            print(f"   Found {len(results)} results")
            for r in results[:3]:
                page = r.get("metadata", {}).get("page_number", "?")
                score = r.get("score", 0)
                print(f"   - Page {page}, score: {score:.4f}")
        
        return results
    
    def clear(self) -> None:
        """Clear the index and all documents."""
        self.index = None
        self.documents = []
        
        # Remove saved files
        if self.index_path.exists():
            index_file = self.index_path / "index.faiss"
            docs_file = self.index_path / "documents.pkl"
            
            if index_file.exists():
                index_file.unlink()
            if docs_file.exists():
                docs_file.unlink()
        
        if self.verbose:
            print("🗑️  Index cleared")
    
    def _get_embeddings(self, texts: List[str]) -> List[List[float]]:
        """Generate embeddings for a list of texts."""
        response = client.embeddings.create(
            model=self.embedding_model,
            input=texts
        )
        return [item.embedding for item in response.data]
    
    def _save(self) -> None:
        """Save index and documents to disk."""
        self.index_path.mkdir(parents=True, exist_ok=True)
        
        index_file = self.index_path / "index.faiss"
        docs_file = self.index_path / "documents.pkl"
        
        # Save FAISS index
        if self.index is not None:
            faiss.write_index(self.index, str(index_file))
        
        # Save documents metadata
        with open(docs_file, "wb") as f:
            pickle.dump(self.documents, f)
        
        if self.verbose:
            print(f"💾 Index saved to {self.index_path}/")
    
    def _load(self) -> None:
        """Load index and documents from disk."""
        index_file = self.index_path / "index.faiss"
        docs_file = self.index_path / "documents.pkl"
        
        if index_file.exists() and docs_file.exists():
            self.index = faiss.read_index(str(index_file))
            
            with open(docs_file, "rb") as f:
                self.documents = pickle.load(f)
            
            if self.verbose:
                print(f"📂 Loaded index from {self.index_path}/")
                print(f"   Vectors: {self.index.ntotal}")
                print(f"   Documents: {len(self.documents)}")
    
    @property
    def count(self) -> int:
        """Return number of vectors in the index."""
        return self.index.ntotal if self.index else 0


# Convenience function for quick usage
def embed_and_store(chunks: List[Dict], index_path: str = "faiss_index") -> FAISSStore:
    """
    Quick function to embed chunks and store in FAISS.
    
    Args:
        chunks: Chunks from EnhancedChunker.to_vectordb_format()
        index_path: Where to store the index
        
    Returns:
        FAISSStore instance with indexed documents
    """
    store = FAISSStore(index_path=index_path)
    store.clear()  # Start fresh
    store.add_documents(chunks)
    return store


if __name__ == "__main__":
    # Test with sample chunks
    sample_chunks = [
        {
            "text": "[Source: test.pdf | Page 1 | Page 1]\n\nThis is a test document about shipping invoices. The total amount is $500.",
            "metadata": {
                "content_type": "text",
                "page_number": 1,
                "section": "Page 1"
            }
        },
        {
            "text": "[Source: test.pdf | Table 1 (Key-Value) | Page 2]\n\nInvoice Number: INV-001\nDate: 2025-01-15\nPayment Due: 2025-02-15",
            "metadata": {
                "content_type": "table_kv",
                "page_number": 2,
                "section": "Table 1"
            }
        },
        {
            "text": "[Source: test.pdf | Page 3 | Page 3]\n\nShipping details: Express delivery to New York. Weight: 5 lbs.",
            "metadata": {
                "content_type": "text",
                "page_number": 3,
                "section": "Page 3"
            }
        }
    ]
    
    print("Testing FAISS Store...")
    
    # Create and populate store
    store = FAISSStore(index_path="test_faiss_index")
    store.clear()
    store.add_documents(sample_chunks)
    
    # Test search
    results = store.search("What is the invoice number?", k=2)
    
    print(f"\n📋 Search Results:")
    for r in results:
        print(f"  - Page {r['metadata']['page_number']}: {r['text'][:80]}...")
        print(f"    Score: {r['score']:.4f}")

