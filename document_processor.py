"""
Document Processor Module

Provides a universal interface for processing and chunking different file formats
(PDF, Code, HTML, XML, Text) with structure-aware logic.
"""

import os
from typing import List, Dict, Any, Optional
from dataclasses import dataclass, asdict

from langchain_text_splitters import RecursiveCharacterTextSplitter, Language

from azure_ocr import analyze_layout_rest
from enhanced_chunker import EnhancedChunker, EnhancedChunk


@dataclass
class UniversalChunk:
    """Standardized chunk format for the entire system."""
    content: str
    metadata: Dict[str, Any]


class DocumentProcessor:
    """
    Orchestrates document loading and chunking based on file extension.
    Uses structure-aware splitters for code and markup, and Azure DI for PDFs.
    """

    EXTENSION_TO_LANGUAGE = {
        ".py": Language.PYTHON,
        ".js": Language.JS,
        ".ts": Language.TS,
        ".tsx": Language.TS,
        ".html": Language.HTML,
        ".xml": Language.HTML,  # XML effectively uses HTML structure logic
        ".cpp": Language.CPP,
        ".c": Language.CPP,
    }

    def __init__(self, chunk_size: int = 1000, chunk_overlap: int = 100):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.pdf_chunker = EnhancedChunker(config={
            "min_chunk_length": 50,
            "max_chunk_length": chunk_size,
        })

    def process_file(self, file_name: str, content: str) -> List[UniversalChunk]:
        """
        Routes the file to the appropriate splitter based on extension.
        
        Args:
            file_name: Name of the file including extension
            content: Raw text content (not used for PDFs which are processed by path)
            
        Returns:
            List of UniversalChunk objects
        """
        _, extension = os.path.splitext(file_name.lower())
        
        if extension in self.EXTENSION_TO_LANGUAGE:
            return self._process_structured_text(file_name, content, self.EXTENSION_TO_LANGUAGE[extension])
        
        if extension == ".pdf":
            # PDF processing requires the file path, handled separately in the UI
            # This method assumes content is already extracted or handled by external caller
            raise ValueError("PDF files should be processed using process_pdf_file(path)")

        # Default fallback for text/markdown
        return self._process_plain_text(file_name, content)

    def process_pdf_file(self, file_path: str, original_file_name: Optional[str] = None) -> List[UniversalChunk]:
        """
        Processes a PDF file using Azure Document Intelligence.
        """
        file_name = original_file_name or os.path.basename(file_path)
        raw_ocr = analyze_layout_rest(file_path)
        enhanced_chunks = self.pdf_chunker.extract_chunks(raw_ocr, filename=file_name)
        
        universal_chunks = []
        for i, chunk in enumerate(enhanced_chunks):
            metadata = {
                "source": file_name,
                "file_type": "pdf",
                "content_type": chunk.content_type,
                "page_number": chunk.page_number,
                "section": chunk.section,
                "chunk_index": i,
                **chunk.metadata
            }
            universal_chunks.append(UniversalChunk(content=chunk.content, metadata=metadata))
            
        return universal_chunks

    def _process_structured_text(self, file_name: str, content: str, language: Language) -> List[UniversalChunk]:
        """Processes source code or markup using LangChain's language-aware splitters."""
        splitter = RecursiveCharacterTextSplitter.from_language(
            language=language,
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap
        )
        texts = splitter.split_text(content)
        
        return [
            UniversalChunk(
                content=text,
                metadata={
                    "source": file_name,
                    "file_type": "code/markup",
                    "language": language.value,
                    "chunk_index": i
                }
            )
            for i, text in enumerate(texts)
        ]

    def _process_plain_text(self, file_name: str, content: str) -> List[UniversalChunk]:
        """Processes plain text or markdown using a standard recursive splitter."""
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
            separators=["\n\n", "\n", " ", ""]
        )
        texts = splitter.split_text(content)
        
        return [
            UniversalChunk(
                content=text,
                metadata={
                    "source": file_name,
                    "file_type": "text",
                    "chunk_index": i
                }
            )
            for i, text in enumerate(texts)
        ]

