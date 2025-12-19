"""
Test Pipeline: OCR -> Chunk -> FAISS -> Map-Reduce

End-to-end test of the document processing pipeline with FAISS retrieval
and map-reduce for answer synthesis.

Flow:
1. Azure OCR extracts text/tables from PDF
2. EnhancedChunker creates smart chunks
3. FAISS indexes chunks with OpenAI embeddings
4. For each question: retrieve top-k similar chunks → map-reduce → answer
"""

import os
import sys
from pathlib import Path

# Fix Windows console encoding for UTF-8
if sys.platform == "win32":
    sys.stdout.reconfigure(encoding='utf-8')

from azure_ocr import analyze_layout_rest
from enhanced_chunker import EnhancedChunker
from faiss_store import FAISSStore
from map_reduce_retriever import MapReduceRetriever


def test_pipeline(pdf_path: str, questions: list[str] = None, top_k: int = 10):
    """
    Run full pipeline on a PDF and answer questions using FAISS + map-reduce.
    
    Args:
        pdf_path: Path to the PDF file
        questions: List of questions to ask (uses defaults if None)
        top_k: Number of chunks to retrieve per question
    """
    # Validate file exists
    if not Path(pdf_path).exists():
        print(f"❌ File not found: {pdf_path}")
        sys.exit(1)
    
    filename = Path(pdf_path).name
    
    print(f"\n{'='*70}")
    print(f"🚀 FULL PIPELINE TEST (with FAISS)")
    print(f"{'='*70}")
    print(f"   PDF: {filename}")
    print(f"   Top-K retrieval: {top_k}")
    print(f"{'='*70}")
    
    # =========================================================================
    # STEP 1: Azure OCR
    # =========================================================================
    print(f"\n📡 STEP 1: Sending to Azure Document Intelligence...")
    raw_ocr = analyze_layout_rest(pdf_path)
    
    # =========================================================================
    # STEP 2: Chunking
    # =========================================================================
    print(f"\n📄 STEP 2: Chunking document...")
    chunker = EnhancedChunker()
    chunks = chunker.extract_chunks(raw_ocr, filename)
    vectordb_chunks = chunker.to_vectordb_format(chunks)
    
    print(f"\n📊 Chunk Summary:")
    print(f"   Total chunks: {len(vectordb_chunks)}")
    
    # Count by type
    type_counts = {}
    for chunk in vectordb_chunks:
        ctype = chunk["metadata"].get("content_type", "unknown")
        type_counts[ctype] = type_counts.get(ctype, 0) + 1
    
    for ctype, count in type_counts.items():
        print(f"   - {ctype}: {count}")
    
    # =========================================================================
    # STEP 3: FAISS Indexing
    # =========================================================================
    print(f"\n📦 STEP 3: Indexing chunks in FAISS...")
    
    # Create index path based on filename
    index_name = Path(pdf_path).stem.replace(" ", "_")
    index_path = f"faiss_index_{index_name}"
    
    store = FAISSStore(index_path=index_path, verbose=True)
    store.clear()  # Start fresh for this document
    store.add_documents(vectordb_chunks)
    
    # =========================================================================
    # STEP 4: FAISS Retrieval + Map-Reduce Q&A
    # =========================================================================
    print(f"\n🔄 STEP 4: FAISS Retrieval + Map-Reduce Q&A...")
    
    # Default questions for invoice documents
    if questions is None:
        questions = [
            "What is the total invoice amount?",
            "What is the payment due date?",
            "What are the extra charges breakdown?",
            "How many shipments are in this invoice?",
        ]
    
    retriever = MapReduceRetriever(verbose=True)
    
    results = []
    for i, question in enumerate(questions, 1):
        print(f"\n{'='*70}")
        print(f"❓ QUESTION {i}: {question}")
        print(f"{'='*70}")
        
        # Retrieve relevant chunks using FAISS
        retrieved_chunks = store.search(question, k=top_k)
        
        print(f"\n   📥 Retrieved {len(retrieved_chunks)} chunks from FAISS")
        
        # Map-reduce over retrieved chunks
        result = retriever.answer(question, retrieved_chunks)
        results.append({
            "question": question,
            "answer": result.answer,
            "sources": result.sources,
            "relevant_chunks": result.relevant_chunk_count,
            "retrieved_chunks": len(retrieved_chunks),
            "total_chunks": store.count
        })
    
    # =========================================================================
    # SUMMARY
    # =========================================================================
    print(f"\n{'='*70}")
    print(f"📋 RESULTS SUMMARY")
    print(f"{'='*70}")
    
    for i, r in enumerate(results, 1):
        print(f"\n{'─'*70}")
        print(f"Q{i}: {r['question']}")
        print(f"{'─'*70}")
        print(f"📝 Answer:\n{r['answer']}")
        print(f"\n📚 Sources: {r['relevant_chunks']}/{r['retrieved_chunks']} retrieved chunks had relevant info")
        print(f"   (Retrieved {r['retrieved_chunks']} of {r['total_chunks']} total chunks)")
        if r['sources']:
            for src in r['sources'][:3]:  # Show first 3 sources
                print(f"   - Page {src['page']}, {src['section']} ({src['type']})")
    
    print(f"\n{'='*70}")
    print(f"✅ PIPELINE TEST COMPLETE")
    print(f"{'='*70}")
    
    return results


def interactive_mode(pdf_path: str, top_k: int = 10):
    """
    Interactive Q&A mode - ask your own questions with FAISS retrieval.
    
    Args:
        pdf_path: Path to the PDF file
        top_k: Number of chunks to retrieve per question
    """
    if not Path(pdf_path).exists():
        print(f"❌ File not found: {pdf_path}")
        sys.exit(1)
    
    filename = Path(pdf_path).name
    
    print(f"\n📡 Processing {filename}...")
    
    # OCR and chunk once
    raw_ocr = analyze_layout_rest(pdf_path)
    chunker = EnhancedChunker()
    chunks = chunker.extract_chunks(raw_ocr, filename)
    vectordb_chunks = chunker.to_vectordb_format(chunks)
    
    # Index in FAISS
    print(f"\n📦 Indexing {len(vectordb_chunks)} chunks in FAISS...")
    index_name = Path(pdf_path).stem.replace(" ", "_")
    index_path = f"faiss_index_{index_name}"
    
    store = FAISSStore(index_path=index_path, verbose=False)
    store.clear()
    store.add_documents(vectordb_chunks)
    
    print(f"✅ Ready! {store.count} chunks indexed.")
    print(f"   Top-K retrieval: {top_k}")
    print(f"Type your questions (or 'quit' to exit)\n")
    
    retriever = MapReduceRetriever(verbose=False)
    
    while True:
        try:
            question = input("❓ Your question: ").strip()
            if question.lower() in ['quit', 'exit', 'q']:
                print("👋 Goodbye!")
                break
            if not question:
                continue
            
            # Retrieve with FAISS then answer
            retrieved = store.search(question, k=top_k)
            result = retriever.answer(question, retrieved)
            
            print(f"\n📝 Answer:\n{result.answer}")
            print(f"\n📚 ({result.relevant_chunk_count}/{len(retrieved)} retrieved chunks used)\n")
            
        except KeyboardInterrupt:
            print("\n👋 Goodbye!")
            break


def test_all_pdfs(top_k: int = 10):
    """
    Test pipeline on all PDF files in the current directory.
    """
    pdf_files = list(Path(".").glob("*.pdf")) + list(Path(".").glob("*.PDF"))
    
    if not pdf_files:
        print("❌ No PDF files found in current directory")
        return
    
    print(f"\n📁 Found {len(pdf_files)} PDF files:")
    for f in pdf_files:
        print(f"   - {f.name}")
    
    for pdf in pdf_files:
        print(f"\n\n{'#'*70}")
        print(f"# Processing: {pdf.name}")
        print(f"{'#'*70}")
        test_pipeline(str(pdf), top_k=top_k)


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Test the full document processing pipeline with FAISS")
    parser.add_argument("pdf", nargs="?", default="DHL 1 (2) 2.pdf", help="Path to PDF file")
    parser.add_argument("-i", "--interactive", action="store_true", help="Interactive Q&A mode")
    parser.add_argument("-q", "--question", action="append", help="Custom question(s) to ask")
    parser.add_argument("-k", "--top-k", type=int, default=10, help="Number of chunks to retrieve (default: 10)")
    parser.add_argument("--all", action="store_true", help="Process all PDFs in current directory")
    
    args = parser.parse_args()
    
    if args.all:
        test_all_pdfs(top_k=args.top_k)
    elif args.interactive:
        interactive_mode(args.pdf, top_k=args.top_k)
    else:
        questions = args.question if args.question else None
        test_pipeline(args.pdf, questions, top_k=args.top_k)
