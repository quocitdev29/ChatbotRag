"""
Vector search wrapper for Construction-RAG system.
Handles query embedding, Qdrant search, and result post-processing.
"""

import logging
import time
import re
from typing import List, Dict, Optional, Any

logger = logging.getLogger(__name__)


class VectorSearcher:
    """
    Vector search wrapper that orchestrates embedding and Qdrant search.
    Provides post-processing, deduplication, and formatting for RAG.
    """
    
    def __init__(self, embedder, vector_store, config):
        """
        Initialize vector searcher.
        
        Args:
            embedder: JinaEmbedder instance
            vector_store: QdrantStore instance
            config: Settings object
        """
        self.embedder = embedder
        self.vector_store = vector_store
        self.config = config
        self.collection_name = config.QDRANT_COLLECTION
        
        logger.info("VectorSearcher initialized")
    
    def _normalize_query(self, query: str) -> str:
        """
        Normalize Vietnamese query text.
        
        Args:
            query: Raw query string
            
        Returns:
            Normalized query
        """
        # Remove extra whitespace
        query = re.sub(r'\s+', ' ', query).strip()
        
        # Remove trailing punctuation like ? ! .
        query = re.sub(r'[?!.]+$', '', query).strip()
        
        return query
    
    def search(
        self,
        query: str,
        top_k: Optional[int] = None,
        score_threshold: Optional[float] = None,
        filters: Optional[Dict[str, Any]] = None
    ) -> List[Dict[str, Any]]:
        """
        Search for relevant chunks using semantic similarity.
        
        Args:
            query: Search query text
            top_k: Number of results to return (default from config)
            score_threshold: Minimum similarity score (default from config)
            filters: Optional Qdrant filters
            
        Returns:
            List of chunks with metadata and scores
        """
        if not query or not query.strip():
            logger.warning("Empty query provided")
            return []
        
        # Use config defaults if not provided
        if top_k is None:
            top_k = self.config.RAG_TOP_K
        if score_threshold is None:
            score_threshold = self.config.RAG_SCORE_THRESHOLD
        
        # Normalize query
        normalized_query = self._normalize_query(query)
        logger.info(f"Searching for: '{normalized_query}' (top_k={top_k}, threshold={score_threshold})")
        
        try:
            start_time = time.time()
            
            # Generate query embedding. JinaEmbedder exposes an async method and
            # a sync wrapper; this search method is synchronous.
            if hasattr(self.embedder, "embed_query_sync"):
                query_vector = self.embedder.embed_query_sync(normalized_query)
            else:
                import asyncio

                query_vector = asyncio.run(
                    self.embedder.embed_query(normalized_query)
                )
            embed_time = time.time() - start_time
            logger.info(f"Query embedding generated in {embed_time:.3f}s")
            
            # Search Qdrant
            search_start = time.time()
            results = self.vector_store.search(
                query_vector=query_vector,
                collection_name=self.collection_name,
                top_k=top_k,
                filters=filters
            )
            search_time = time.time() - search_start
            logger.info(f"Vector search completed in {search_time:.3f}s, found {len(results)} results")
            
            # Post-process results
            processed_results = self._post_process_results(results, score_threshold)
            
            total_time = time.time() - start_time
            logger.info(f"Total search time: {total_time:.3f}s, returned {len(processed_results)} chunks")
            
            return processed_results
            
        except Exception as e:
            logger.error(f"Search failed: {e}")
            raise RuntimeError(f"Vector search failed: {str(e)}")
    
    async def search_async(
        self,
        query: str,
        top_k: Optional[int] = None,
        score_threshold: Optional[float] = None,
        filters: Optional[Dict[str, Any]] = None
    ) -> List[Dict[str, Any]]:
        """
        Async version of search.
        
        Args:
            query: Search query text
            top_k: Number of results
            score_threshold: Minimum score
            filters: Optional filters
            
        Returns:
            List of chunks
        """
        import asyncio
        return await asyncio.to_thread(self.search, query, top_k, score_threshold, filters)
    
    def search_with_metadata(
        self,
        query: str,
        **kwargs
    ) -> Dict[str, Any]:
        """
        Search and return results with detailed metadata.
        
        Args:
            query: Search query
            **kwargs: Additional search parameters
            
        Returns:
            Dict with 'results', 'metadata', and 'query' fields
        """
        start_time = time.time()
        
        results = self.search(query, **kwargs)
        
        # Compute metadata
        metadata = {
            "query": query,
            "total_time": time.time() - start_time,
            "num_results": len(results),
            "top_k": kwargs.get("top_k", self.config.RAG_TOP_K),
            "score_threshold": kwargs.get("score_threshold", self.config.RAG_SCORE_THRESHOLD),
        }
        
        if results:
            scores = [r.get('score', 0) for r in results]
            metadata.update({
                "max_score": max(scores),
                "min_score": min(scores),
                "avg_score": sum(scores) / len(scores),
            })
        
        return {
            "results": results,
            "metadata": metadata,
            "query": query
        }
    
    def _post_process_results(
        self,
        results: List[Dict[str, Any]],
        score_threshold: float
    ) -> List[Dict[str, Any]]:
        """
        Post-process search results.
        
        Args:
            results: Raw search results from Qdrant
            score_threshold: Minimum score to keep
            
        Returns:
            Processed results
        """
        if not results:
            return []
        
        processed = []
        seen_content = set()
        
        for result in results:
            # Extract payload and score
            payload = result.get('payload', {})
            score = result.get('score', 0.0)
            
            # Apply score threshold
            if score < score_threshold:
                logger.debug(f"Filtered out result with score {score:.4f} (threshold: {score_threshold})")
                continue
            
            # Get content for deduplication
            content = payload.get('content', '')
            
            # Simple deduplication based on content prefix
            content_key = content[:100] if len(content) > 100 else content
            if content_key in seen_content:
                logger.debug(f"Filtered duplicate chunk")
                continue
            seen_content.add(content_key)
            
            # Format result
            processed_result = {
                'chunk_id': payload.get('chunk_id') or result.get('id'),
                'score': score,
                'content': content,
                'chunk_type': payload.get('chunk_type', 'text'),
                'page_start': payload.get('page_start'),
                'page_end': payload.get('page_end'),
                'section_id': payload.get('section_id'),
                'section_number': payload.get('section_number'),
                'section_title': payload.get('section_title', ''),
                'section_label': payload.get('section_label', ''),
                'section_labels': payload.get('section_labels', []),
                'chapter': payload.get('chapter'),
                'citation': payload.get('citation', ''),
                'table_ids': payload.get('table_ids', []),
                'image_ids': payload.get('image_ids', []),
                'formula_ids': payload.get('formula_ids', []),
                'image_path': payload.get('image_path')
                or (payload.get('metadata') or {}).get('image_path'),
                'row_start': payload.get('row_start'),
                'row_end': payload.get('row_end'),
                'row_count': payload.get('row_count'),
                'document_id': payload.get('document_id', 'unknown'),
            }
            
            # Add optional metadata
            payload_metadata = payload.get('metadata')
            if payload_metadata:
                processed_result['metadata'] = payload_metadata
                # The structural chunker stores document_id inside metadata.
                processed_result['document_id'] = payload_metadata.get(
                    'document_id', processed_result['document_id']
                )
            
            processed.append(processed_result)
        
        logger.info(f"Post-processing: {len(results)} -> {len(processed)} chunks (after dedup and filtering)")
        
        return processed
    
    def format_results_for_display(self, results: List[Dict[str, Any]]) -> str:
        """
        Format search results as human-readable text.
        
        Args:
            results: Search results
            
        Returns:
            Formatted string
        """
        if not results:
            return "Không tìm thấy kết quả."
        
        lines = []
        for i, result in enumerate(results, 1):
            score = result.get('score', 0)
            chunk_type = result.get('chunk_type', 'text')
            page_start = result.get('page_start', '?')
            page_end = result.get('page_end', page_start)
            section = result.get('section_title', 'Không rõ phần')
            content = result.get('content', '')
            
            lines.append(f"\n[{i}] Score: {score:.4f}")
            lines.append(f"    Loại: {chunk_type}")
            
            # Page info
            if page_end and page_end != page_start:
                lines.append(f"    Trang: {page_start}-{page_end}")
            else:
                lines.append(f"    Trang: {page_start}")
            
            lines.append(f"    Phần: {section}")
            
            # Content preview
            preview = content[:200].replace('\n', ' ')
            if len(content) > 200:
                preview += '...'
            lines.append(f"    Nội dung: {preview}")
        
        return '\n'.join(lines)


def create_vector_searcher():
    """
    Factory function to create VectorSearcher from global settings.
    
    Returns:
        VectorSearcher instance
    """
    from app.core.config import settings
    from app.embedding.jina_embedding import create_embedder
    from app.vector_store.qdrant_store import create_vector_store
    
    embedder = create_embedder()
    vector_store = create_vector_store()
    
    return VectorSearcher(embedder, vector_store, settings)
