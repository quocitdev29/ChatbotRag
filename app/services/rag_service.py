"""
RAG Service for Construction-RAG system.
Orchestrates retrieval and generation for Vietnamese construction Q&A.
"""

import asyncio
import logging
import time
from typing import List, Dict, Any, Optional, Iterator

from app.generation.prompt import (
    create_rag_prompt,
    format_context,
    get_chunk_citation,
    NO_ANSWER_RESPONSE,
    should_use_fallback
)

logger = logging.getLogger(__name__)


class RAGService:
    """
    Complete RAG pipeline orchestration.
    Handles query processing, retrieval, generation, and response formatting.
    """
    
    def __init__(self, vector_searcher, llm, config):
        """
        Initialize RAG service.
        
        Args:
            vector_searcher: VectorSearcher instance
            llm: LLMClient instance (Gemini, Groq, OpenRouter, OpenAI or Ollama)
            config: Settings object
        """
        self.vector_searcher = vector_searcher
        self.llm = llm
        self.config = config
        
        logger.info("RAGService initialized")
    
    def _normalize_query(self, query: str) -> str:
        """
        Clean and normalize Vietnamese query text.
        
        Args:
            query: Raw query
            
        Returns:
            Normalized query
        """
        import re
        
        # Remove extra whitespace
        query = re.sub(r'\s+', ' ', query).strip()
        
        # Remove trailing question marks
        query = re.sub(r'\?+$', '', query).strip()
        
        return query
    
    def _prepare_context(
        self,
        search_results: List[Dict[str, Any]],
        max_chunks: Optional[int] = None
    ) -> str:
        """
        Format retrieved chunks into context string for LLM.
        
        Args:
            search_results: List of retrieved chunks
            max_chunks: Maximum chunks to include (default from config)
            
        Returns:
            Formatted context string
        """
        if max_chunks is None:
            max_chunks = self.config.RAG_TOP_K
        
        # Limit by token count if needed
        # For now, just use max_chunks
        return format_context(search_results, max_chunks=max_chunks)
    
    def _format_response(
        self,
        llm_response: str,
        sources: List[Dict[str, Any]],
        retrieval_time: float,
        generation_time: float,
        query: str
    ) -> Dict[str, Any]:
        """
        Structure response with answer, sources, and metadata.
        
        Args:
            llm_response: Generated answer from LLM
            sources: Retrieved source chunks
            retrieval_time: Time for retrieval
            generation_time: Time for generation
            query: Original query
            
        Returns:
            Structured response dict
        """
        # Format sources for output
        formatted_sources = []
        for i, source in enumerate(sources, 1):
            page_start = source.get('page_start', '?')
            page_end = source.get('page_end', page_start)
            metadata = source.get('metadata') or {}

            formatted_source = {
                'index': i,
                'chunk_id': source.get('chunk_id'),
                'score': source.get('score', 0),
                'page': page_start if page_start == page_end else f"{page_start}-{page_end}",
                'section': (
                    source.get('section_label')
                    or source.get('section_title')
                    or 'Không rõ phần'
                ),
                'section_labels': source.get('section_labels', []),
                'citation': get_chunk_citation(source),
                'chunk_type': source.get('chunk_type', 'text'),
                'table_ids': source.get('table_ids', []),
                'image_ids': source.get('image_ids', []),
                'formula_ids': source.get('formula_ids', []),
                'image_path': source.get('image_path') or metadata.get('image_path'),
                'snippet': source.get('content', '')[:200]  # First 200 chars
            }
            formatted_sources.append(formatted_source)
        
        return {
            'answer': llm_response,
            'sources': formatted_sources,
            'metadata': {
                'query': query,
                'num_sources': len(sources),
                'retrieval_time': round(retrieval_time, 3),
                'generation_time': round(generation_time, 3),
                'total_time': round(retrieval_time + generation_time, 3),
                'model': self.llm.model_name,
                'timestamp': time.time()
            }
        }
    
    def query(
        self,
        query_text: str,
        top_k: Optional[int] = None,
        score_threshold: Optional[float] = None
    ) -> Dict[str, Any]:
        """
        Main RAG query method (synchronous).
        
        Args:
            query_text: User query
            top_k: Number of chunks to retrieve
            score_threshold: Minimum similarity score
            
        Returns:
            Response dict with answer, sources, and metadata
            
        Raises:
            ValueError: If query is empty
            RuntimeError: If RAG pipeline fails
        """
        if not query_text or not query_text.strip():
            raise ValueError("Query cannot be empty")
        
        try:
            start_time = time.time()
            
            # Normalize query
            normalized_query = self._normalize_query(query_text)
            logger.info(f"RAG query: '{normalized_query}'")
            
            # Step 1: Vector search
            retrieval_start = time.time()
            search_results = self.vector_searcher.search(
                query=normalized_query,
                top_k=top_k,
                score_threshold=score_threshold
            )
            retrieval_time = time.time() - retrieval_start
            logger.info(f"Retrieved {len(search_results)} chunks in {retrieval_time:.3f}s")
            
            # Check if we have good results
            if should_use_fallback(search_results, score_threshold or self.config.RAG_SCORE_THRESHOLD):
                logger.warning("No high-quality results found, using fallback response")
                return self._format_response(
                    llm_response=NO_ANSWER_RESPONSE,
                    sources=search_results,
                    retrieval_time=retrieval_time,
                    generation_time=0.0,
                    query=normalized_query
                )
            
            # Step 2: Prepare context
            context = self._prepare_context(search_results)
            logger.info(f"Context prepared: {len(context)} chars")
            
            # Step 3: Generate answer
            generation_start = time.time()
            prompt = create_rag_prompt(
                normalized_query,
                search_results,
                max_chunks=self.config.RAG_TOP_K,
            )
            
            try:
                answer = self.llm.generate(prompt)
            except Exception as e:
                logger.error(f"LLM generation failed: {e}")
                # Return context with error message
                answer = (
                    "Xin lỗi, đã xảy ra lỗi khi tạo câu trả lời. "
                    "Dưới đây là các tài liệu liên quan:\n\n" + context
                )
            
            generation_time = time.time() - generation_start
            logger.info(f"Generated answer in {generation_time:.3f}s ({len(answer)} chars)")
            
            # Step 4: Format response
            response = self._format_response(
                llm_response=answer,
                sources=search_results,
                retrieval_time=retrieval_time,
                generation_time=generation_time,
                query=normalized_query
            )
            
            total_time = time.time() - start_time
            logger.info(f"RAG query completed in {total_time:.3f}s")
            
            return response
            
        except Exception as e:
            logger.error(f"RAG query failed: {e}")
            raise RuntimeError(f"RAG query failed: {str(e)}")
    
    async def query_async(
        self,
        query_text: str,
        top_k: Optional[int] = None,
        score_threshold: Optional[float] = None
    ) -> Dict[str, Any]:
        """
        Async version of RAG query.
        
        Args:
            query_text: User query
            top_k: Number of chunks
            score_threshold: Minimum score
            
        Returns:
            Response dict
        """
        # Run in thread to avoid blocking
        return await asyncio.to_thread(self.query, query_text, top_k, score_threshold)
    
    def query_stream(
        self,
        query_text: str,
        top_k: Optional[int] = None,
        score_threshold: Optional[float] = None
    ) -> Iterator[str]:
        """
        Streaming version of RAG query.
        
        Args:
            query_text: User query
            top_k: Number of chunks
            score_threshold: Minimum score
            
        Yields:
            Text chunks as they are generated
        """
        if not query_text or not query_text.strip():
            raise ValueError("Query cannot be empty")
        
        try:
            # Normalize query
            normalized_query = self._normalize_query(query_text)
            logger.info(f"RAG streaming query: '{normalized_query}'")
            
            # Retrieve
            search_results = self.vector_searcher.search(
                query=normalized_query,
                top_k=top_k,
                score_threshold=score_threshold
            )
            logger.info(f"Retrieved {len(search_results)} chunks")
            
            # Check for fallback
            if should_use_fallback(search_results, score_threshold or self.config.RAG_SCORE_THRESHOLD):
                yield NO_ANSWER_RESPONSE
                return
            
            # Prepare and stream
            prompt = create_rag_prompt(
                normalized_query,
                search_results,
                max_chunks=self.config.RAG_TOP_K,
            )
            
            for chunk in self.llm.generate_stream(prompt):
                yield chunk
            
            logger.info("Streaming completed")
            
        except Exception as e:
            logger.error(f"RAG streaming failed: {e}")
            yield f"Xin lỗi, đã xảy ra lỗi: {str(e)}"
    
    def get_source_summary(self, sources: List[Dict[str, Any]]) -> str:
        """
        Create human-readable source summary in Vietnamese.
        
        Args:
            sources: List of source dicts
            
        Returns:
            Summary string
        """
        if not sources:
            return "Không có nguồn tài liệu."
        
        lines = ["Nguồn tài liệu tham khảo:"]
        for source in sources:
            page = source.get('page', '?')
            section = source.get('section', 'Không rõ phần')
            score = source.get('score', 0)
            lines.append(f"  - {section} (Trang {page}) - Điểm tương đồng: {score:.2f}")
        
        return '\n'.join(lines)
    
    def validate_response(self, response: Dict[str, Any]) -> bool:
        """
        Validate response structure.
        
        Args:
            response: Response dict to validate
            
        Returns:
            True if valid
        """
        required_fields = ['answer', 'sources', 'metadata']
        
        if not all(field in response for field in required_fields):
            return False
        
        if not isinstance(response['answer'], str) or not response['answer'].strip():
            return False
        
        if not isinstance(response['sources'], list):
            return False
        
        if not isinstance(response['metadata'], dict):
            return False
        
        return True


def create_rag_service():
    """
    Factory function to create RAGService from global settings.
    
    Returns:
        RAGService instance
    """
    from app.core.config import settings
    from app.retrieval.vector_search import create_vector_searcher
    from app.generation.llm import create_llm
    
    logger.info("Creating RAG service...")
    
    vector_searcher = create_vector_searcher()
    llm = create_llm()
    
    return RAGService(vector_searcher, llm, settings)
