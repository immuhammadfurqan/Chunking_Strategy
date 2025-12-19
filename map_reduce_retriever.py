"""
Map-Reduce Retriever for RAG

Use at query time to synthesize answers from multiple retrieved chunks.

Flow:
1. Retrieve relevant chunks from vector DB
2. MAP: Get partial answer from each chunk independently
3. REDUCE: Synthesize partial answers into final comprehensive answer

This approach handles:
- Information spread across multiple chunks
- Complex questions requiring synthesis
- Better source attribution
"""

import os
from typing import List, Dict, Optional
from dataclasses import dataclass
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

# Initialize OpenAI client
client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))


@dataclass
class PartialAnswer:
    """Represents an answer extracted from a single chunk."""
    has_answer: bool
    content: Optional[str]
    page_number: Optional[int]
    section: Optional[str]
    content_type: str
    confidence: str  # "high", "medium", "low"


@dataclass 
class FinalAnswer:
    """Represents the final synthesized answer."""
    answer: str
    sources: List[Dict]
    chunk_count: int
    relevant_chunk_count: int


class MapReduceRetriever:
    """
    Map-Reduce strategy for answering questions from retrieved chunks.
    
    Usage:
        retriever = MapReduceRetriever()
        result = retriever.answer(query, retrieved_chunks)
        print(result.answer)
        print(result.sources)
    """
    
    def __init__(
        self,
        model: str = "gpt-4o-mini",
        map_temperature: float = 0,
        reduce_temperature: float = 0.1,
        verbose: bool = True
    ):
        self.model = model
        self.map_temperature = map_temperature
        self.reduce_temperature = reduce_temperature
        self.verbose = verbose
    
    def answer(self, query: str, retrieved_chunks: List[Dict]) -> FinalAnswer:
        """
        Answer a query using map-reduce over retrieved chunks.
        
        Args:
            query: User's question
            retrieved_chunks: Chunks from vector DB (format from EnhancedChunker.to_vectordb_format)
            
        Returns:
            FinalAnswer with synthesized answer and sources
        """
        if self.verbose:
            print(f"\n{'='*60}")
            print("🔄 MAP-REDUCE RETRIEVER")
            print(f"{'='*60}")
            print(f"   Query: {query[:80]}{'...' if len(query) > 80 else ''}")
            print(f"   Retrieved chunks: {len(retrieved_chunks)}")
        
        if not retrieved_chunks:
            return FinalAnswer(
                answer="No relevant information found in the document.",
                sources=[],
                chunk_count=0,
                relevant_chunk_count=0
            )
        
        # MAP PHASE: Extract answer from each chunk
        if self.verbose:
            print(f"\n📍 MAP PHASE - Processing {len(retrieved_chunks)} chunks...")
        
        partial_answers = []
        for idx, chunk in enumerate(retrieved_chunks):
            partial = self._map_chunk(query, chunk, idx)
            if partial.has_answer:
                partial_answers.append(partial)
                if self.verbose:
                    print(f"   ✅ Chunk {idx + 1}: Found relevant info (Page {partial.page_number})")
            else:
                if self.verbose:
                    print(f"   ⬜ Chunk {idx + 1}: No relevant info")
        
        if self.verbose:
            print(f"\n   Relevant chunks: {len(partial_answers)}/{len(retrieved_chunks)}")
        
        if not partial_answers:
            return FinalAnswer(
                answer="The retrieved documents don't contain information relevant to your question.",
                sources=[],
                chunk_count=len(retrieved_chunks),
                relevant_chunk_count=0
            )
        
        # REDUCE PHASE: Synthesize partial answers
        if self.verbose:
            print(f"\n📍 REDUCE PHASE - Synthesizing {len(partial_answers)} partial answers...")
        
        final_answer = self._reduce_answers(query, partial_answers)
        
        sources = [
            {
                "page": p.page_number,
                "section": p.section,
                "type": p.content_type,
                "confidence": p.confidence
            }
            for p in partial_answers
        ]
        
        if self.verbose:
            print(f"   ✅ Synthesis complete")
            print(f"\n{'='*60}")
        
        return FinalAnswer(
            answer=final_answer,
            sources=sources,
            chunk_count=len(retrieved_chunks),
            relevant_chunk_count=len(partial_answers)
        )
    
    def _map_chunk(self, query: str, chunk: Dict, chunk_idx: int) -> PartialAnswer:
        """
        MAP: Extract answer from a single chunk.
        
        Returns partial answer with relevance assessment.
        """
        text = chunk.get("text", "")
        metadata = chunk.get("metadata", {})
        
        # Customize prompt based on content type
        content_type = metadata.get("content_type", "text")
        type_hint = ""
        if content_type == "table":
            type_hint = "This is a table. Look for data in rows and columns."
        elif content_type == "table_kv":
            type_hint = "This is a key-value table (like a form). Look for field names and values."
        
        system_prompt = f"""You extract information from document sections to answer questions.
{type_hint}

Your task:
- Look for ANY information in the document section that relates to the question
- Be generous in finding relevance - partial matches count
- Extract specific facts, numbers, dates, names if present

Response format:
- If you find relevant information: Start with "FOUND:" then provide the answer
- If there is truly nothing relevant: Respond with exactly "NOT_FOUND"

Examples:
Q: "What is the price?" Section has "$500 fee" → "FOUND: The fee is $500"
Q: "What is the deadline?" Section has "delivery by March" → "FOUND: Delivery is by March"
Q: "What is the color?" Section only has pricing info → "NOT_FOUND" """

        response = client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": f"Document Section:\n{text}\n\nQuestion: {query}"}
            ],
            temperature=self.map_temperature,
            max_tokens=500
        )
        
        answer_text = response.choices[0].message.content.strip()
        
        # Check if chunk had relevant info
        has_answer = answer_text.upper().startswith("FOUND:")
        
        # Clean up the answer
        if has_answer:
            # Remove the "FOUND:" prefix
            clean_answer = answer_text[6:].strip() if answer_text.upper().startswith("FOUND:") else answer_text
        else:
            clean_answer = None
        
        # Simple confidence based on answer length and specificity
        confidence = "medium"
        if has_answer and clean_answer:
            if any(char.isdigit() for char in clean_answer):
                confidence = "high"  # Has specific numbers
            elif len(clean_answer) > 100:
                confidence = "high"  # Detailed answer
        
        return PartialAnswer(
            has_answer=has_answer,
            content=clean_answer,
            page_number=metadata.get("page_number"),
            section=metadata.get("section"),
            content_type=content_type,
            confidence=confidence
        )
    
    def _reduce_answers(self, query: str, partial_answers: List[PartialAnswer]) -> str:
        """
        REDUCE: Synthesize partial answers into final comprehensive answer.
        """
        # Format partial answers with source attribution
        formatted_parts = []
        for i, p in enumerate(partial_answers, 1):
            source_label = f"[Source {i}: Page {p.page_number}, {p.section}]"
            formatted_parts.append(f"{source_label}\n{p.content}")
        
        combined = "\n\n---\n\n".join(formatted_parts)
        
        system_prompt = """You are synthesizing information from multiple document sections to answer a question.

Instructions:
1. Combine the information into a single, coherent answer
2. Do not repeat the same information
3. If sources provide different details, include all of them
4. If sources contradict each other, note the discrepancy
5. Cite sources as [Source N] when referencing specific information
6. Be comprehensive but concise
7. Use bullet points or structure if the answer has multiple parts"""

        response = client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": f"Question: {query}\n\nInformation from document sections:\n\n{combined}"}
            ],
            temperature=self.reduce_temperature,
            max_tokens=1000
        )
        
        return response.choices[0].message.content.strip()
    
    def answer_with_context(
        self, 
        query: str, 
        retrieved_chunks: List[Dict],
        conversation_history: List[Dict] = None
    ) -> FinalAnswer:
        """
        Answer with conversation context for follow-up questions.
        
        Args:
            query: Current question
            retrieved_chunks: Chunks from vector DB
            conversation_history: List of {"role": "user"|"assistant", "content": str}
        """
        # Build context-aware query
        if conversation_history:
            context_summary = self._summarize_conversation(conversation_history)
            enhanced_query = f"Previous context: {context_summary}\n\nCurrent question: {query}"
        else:
            enhanced_query = query
        
        return self.answer(enhanced_query, retrieved_chunks)
    
    def _summarize_conversation(self, history: List[Dict]) -> str:
        """Summarize conversation history for context."""
        if not history:
            return ""
        
        # Take last 3 exchanges max
        recent = history[-6:] if len(history) > 6 else history
        
        response = client.chat.completions.create(
            model=self.model,
            messages=[
                {
                    "role": "system", 
                    "content": "Summarize this conversation in 1-2 sentences, focusing on what was discussed."
                },
                {
                    "role": "user",
                    "content": "\n".join([f"{m['role']}: {m['content']}" for m in recent])
                }
            ],
            temperature=0,
            max_tokens=100
        )
        
        return response.choices[0].message.content.strip()


# Convenience function for simple usage
def map_reduce_answer(query: str, chunks: List[Dict], model: str = "gpt-4o-mini") -> str:
    """
    Quick function to get an answer using map-reduce.
    
    Args:
        query: The question
        chunks: Retrieved chunks from vector DB
        model: OpenAI model to use
        
    Returns:
        Answer string
    """
    retriever = MapReduceRetriever(model=model, verbose=False)
    result = retriever.answer(query, chunks)
    return result.answer


if __name__ == "__main__":
    # Example usage
    example_chunks = [
        {
            "text": "[Source: contract.pdf | Page 1 | Page 1]\n\nThis Agreement is entered into between Party A (the 'Vendor') and Party B (the 'Client'). The contract value is $500,000 for the delivery of software services.",
            "metadata": {
                "content_type": "text",
                "page_number": 1,
                "section": "Page 1"
            }
        },
        {
            "text": "[Source: contract.pdf | Table 1 (Key-Value) | Page 2]\n\nPayment Terms: Net 30\nDelivery Date: March 15, 2025\nWarranty Period: 12 months",
            "metadata": {
                "content_type": "table_kv",
                "page_number": 2,
                "section": "Table 1"
            }
        },
        {
            "text": "[Source: contract.pdf | Page 5 | Page 5]\n\nParty A shall deliver all software components by the agreed delivery date. Late delivery will incur a penalty of 1% per week, up to a maximum of 10%.",
            "metadata": {
                "content_type": "text",
                "page_number": 5,
                "section": "Page 5"
            }
        }
    ]
    
    retriever = MapReduceRetriever(verbose=True)
    
    # Test query
    result = retriever.answer(
        "What are the payment terms and penalties in this contract?",
        example_chunks
    )
    
    print(f"\n{'='*60}")
    print("📋 FINAL ANSWER")
    print(f"{'='*60}")
    print(result.answer)
    print(f"\n📚 Sources: {result.sources}")

