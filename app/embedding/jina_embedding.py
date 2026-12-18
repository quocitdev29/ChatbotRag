"""
Jina AI Embeddings v3 implementation with dual mode support (API + local).
Supports Vietnamese text and provides both sync and async interfaces.
"""

import asyncio
import logging
import time
from typing import List, Optional, Literal
import numpy as np

logger = logging.getLogger(__name__)


class JinaEmbedder:
    """
    Jina AI Embeddings v3 wrapper supporting both API and local modes.
    
    API mode: Uses Jina AI REST API (requires API key)
    Local mode: Uses sentence-transformers locally (requires model download)
    """
    
    def __init__(self, config):
        """
        Initialize Jina embedder.
        
        Args:
            config: Settings object containing Jina configuration
        """
        self.config = config
        self.use_local = config.JINA_USE_LOCAL
        self.api_key = config.JINA_API_KEY
        self.api_url = config.JINA_API_URL
        self.model = config.JINA_MODEL
        self.dimension = config.JINA_DIMENSION
        self.batch_size = config.JINA_BATCH_SIZE
        self.local_model_name = config.JINA_LOCAL_MODEL
        
        # Initialize based on mode
        if self.use_local:
            self._init_local_model()
        else:
            self._init_api_client()
    
    def _init_local_model(self):
        """Initialize local sentence-transformers model."""
        try:
            from sentence_transformers import SentenceTransformer
            logger.info(f"Loading local model: {self.local_model_name}")
            self.local_model = SentenceTransformer(self.local_model_name)
            logger.info("Local model loaded successfully")
        except ImportError:
            logger.error("sentence-transformers not installed. Install with: pip install sentence-transformers")
            raise
        except Exception as e:
            logger.error(f"Failed to load local model: {e}")
            raise
    
    def _init_api_client(self):
        """Initialize API client."""
        import requests
        self.session = requests.Session()
        
        if not self.api_key:
            raise ValueError(
                "JINA_API_KEY required for API mode. "
                "Set JINA_API_KEY in .env or use JINA_USE_LOCAL=true"
            )
        
        self.session.headers.update({
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json"
        })
        logger.info(f"Initialized Jina API client for model: {self.model}")
    
    async def embed_texts(
        self, 
        texts: List[str], 
        task: Literal["retrieval.passage", "retrieval.query"] = "retrieval.passage"
    ) -> List[List[float]]:
        """
        Embed multiple texts asynchronously.
        
        Args:
            texts: List of texts to embed
            task: Task type ('retrieval.passage' for documents, 'retrieval.query' for queries)
        
        Returns:
            List of embedding vectors
        """
        if not texts:
            return []
        
        if self.use_local:
            return await self._embed_local(texts)
        else:
            return await self._embed_api(texts, task)
    
    async def embed_query(self, text: str) -> List[float]:
        """
        Embed a single query text.
        
        Args:
            text: Query text to embed
        
        Returns:
            Embedding vector
        """
        result = await self.embed_texts([text], task="retrieval.query")
        return result[0] if result else []
    
    async def _embed_api(
        self, 
        texts: List[str], 
        task: str,
        max_retries: int = 3
    ) -> List[List[float]]:
        """
        Embed texts using Jina API with retry logic.
        
        Args:
            texts: List of texts to embed
            task: Task type for Jina API
            max_retries: Maximum number of retry attempts
        
        Returns:
            List of embedding vectors
        """
        import requests
        
        url = f"{self.api_url}/embeddings"
        payload = {
            "model": self.model,
            "input": texts,
            "task": task,
            "dimensions": self.dimension
        }
        
        for attempt in range(max_retries):
            try:
                response = self.session.post(url, json=payload, timeout=30)
                
                if response.status_code == 429:
                    # Rate limit hit, exponential backoff
                    wait_time = 2 ** attempt
                    logger.warning(f"Rate limit hit, waiting {wait_time}s before retry {attempt + 1}/{max_retries}")
                    await asyncio.sleep(wait_time)
                    continue
                
                response.raise_for_status()
                data = response.json()
                
                # Extract embeddings from response
                embeddings = []
                if "data" in data:
                    for item in data["data"]:
                        if "embedding" in item:
                            embeddings.append(item["embedding"])
                
                if len(embeddings) != len(texts):
                    logger.error(f"Expected {len(texts)} embeddings, got {len(embeddings)}")
                    raise ValueError("Embedding count mismatch")
                
                logger.debug(f"Successfully embedded {len(texts)} texts via API")
                return embeddings
                
            except requests.exceptions.RequestException as e:
                logger.error(f"API request failed (attempt {attempt + 1}/{max_retries}): {e}")
                if attempt == max_retries - 1:
                    raise
                await asyncio.sleep(2 ** attempt)
        
        raise RuntimeError("Failed to embed texts after all retries")
    
    async def _embed_local(self, texts: List[str]) -> List[List[float]]:
        """
        Embed texts using local sentence-transformers model.
        
        Args:
            texts: List of texts to embed
        
        Returns:
            List of embedding vectors
        """
        try:
            # Run in thread pool to avoid blocking
            loop = asyncio.get_event_loop()
            embeddings = await loop.run_in_executor(
                None, 
                lambda: self.local_model.encode(
                    texts, 
                    normalize_embeddings=True,
                    show_progress_bar=False
                )
            )
            
            # Convert to list format
            embeddings_list = embeddings.tolist()
            logger.debug(f"Successfully embedded {len(texts)} texts locally")
            return embeddings_list
            
        except Exception as e:
            logger.error(f"Local embedding failed: {e}")
            raise
    
    def embed_texts_sync(
        self, 
        texts: List[str], 
        task: Literal["retrieval.passage", "retrieval.query"] = "retrieval.passage"
    ) -> List[List[float]]:
        """
        Synchronous wrapper for embed_texts.
        
        Args:
            texts: List of texts to embed
            task: Task type
        
        Returns:
            List of embedding vectors
        """
        return asyncio.run(self.embed_texts(texts, task))
    
    def embed_query_sync(self, text: str) -> List[float]:
        """
        Synchronous wrapper for embed_query.
        
        Args:
            text: Query text to embed
        
        Returns:
            Embedding vector
        """
        return asyncio.run(self.embed_query(text))
    
    @staticmethod
    def normalize_vector(vector: List[float]) -> List[float]:
        """
        Normalize a vector to unit length.
        
        Args:
            vector: Input vector
        
        Returns:
            Normalized vector
        """
        vec_array = np.array(vector)
        norm = np.linalg.norm(vec_array)
        if norm == 0:
            return vector
        return (vec_array / norm).tolist()
    
    async def embed_chunks(
        self, 
        chunks: List[dict], 
        content_key: str = "content",
        show_progress: bool = True
    ) -> List[dict]:
        """
        Embed chunks from structural chunker output.
        
        Args:
            chunks: List of chunk dictionaries from structural_chunker
            content_key: Key containing text content to embed
            show_progress: Whether to show progress bar
        
        Returns:
            List of chunks with 'embedding' field added
        """
        if not chunks:
            logger.warning("No chunks provided for embedding")
            return []
        
        # Extract texts
        texts = [chunk.get(content_key, "") for chunk in chunks]
        
        # Filter out empty texts
        valid_indices = [i for i, text in enumerate(texts) if text.strip()]
        valid_texts = [texts[i] for i in valid_indices]
        
        if not valid_texts:
            logger.warning("No valid texts found in chunks")
            return chunks
        
        logger.info(f"Embedding {len(valid_texts)} chunks (batch size: {self.batch_size})")
        
        # Process in batches
        all_embeddings = []
        
        if show_progress:
            try:
                from tqdm import tqdm
                iterator = tqdm(
                    range(0, len(valid_texts), self.batch_size),
                    desc="Embedding chunks",
                    unit="batch"
                )
            except ImportError:
                iterator = range(0, len(valid_texts), self.batch_size)
        else:
            iterator = range(0, len(valid_texts), self.batch_size)
        
        for i in iterator:
            batch = valid_texts[i:i + self.batch_size]
            batch_embeddings = await self.embed_texts(batch, task="retrieval.passage")
            all_embeddings.extend(batch_embeddings)
        
        # Add embeddings to chunks
        embedding_idx = 0
        for chunk_idx in valid_indices:
            if embedding_idx < len(all_embeddings):
                chunks[chunk_idx]["embedding"] = all_embeddings[embedding_idx]
                embedding_idx += 1
        
        logger.info(f"Successfully embedded {len(all_embeddings)} chunks")
        return chunks


def create_embedder(config=None):
    """
    Factory function to create JinaEmbedder instance.
    
    Args:
        config: Settings object (uses global settings if None)
    
    Returns:
        JinaEmbedder instance
    """
    if config is None:
        from app.core.config import settings
        config = settings
    
    return JinaEmbedder(config)
