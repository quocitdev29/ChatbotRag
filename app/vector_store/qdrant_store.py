"""
Qdrant vector store implementation for Construction-RAG system.
Uses qdrant-client 1.7.0 API.
"""

import logging
import uuid
from typing import List, Dict, Optional, Any

from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    VectorParams,
    PointStruct,
    Filter,
    FieldCondition,
    MatchValue,
    Range
)

logger = logging.getLogger(__name__)


class QdrantStore:
    """
    Qdrant vector database client for storing and searching document embeddings.
    Supports both local and cloud deployments.
    """
    
    def __init__(self, config):
        """
        Initialize Qdrant store.
        
        Args:
            config: Settings object containing Qdrant configuration
        """
        self.config = config
        self.collection_name = config.QDRANT_COLLECTION
        self.dimension = config.JINA_DIMENSION
        
        # Initialize client based on configuration
        if config.QDRANT_USE_CLOUD and config.QDRANT_CLOUD_URL:
            logger.info(f"Connecting to Qdrant Cloud: {config.QDRANT_CLOUD_URL}")
            self.client = QdrantClient(
                url=config.QDRANT_CLOUD_URL,
                api_key=config.QDRANT_API_KEY
            )
        else:
            url = f"http://{config.QDRANT_HOST}:{config.QDRANT_PORT}"
            logger.info(f"Connecting to local Qdrant: {url}")
            self.client = QdrantClient(
                host=config.QDRANT_HOST,
                port=config.QDRANT_PORT
            )
        
        logger.info(f"Qdrant client initialized for collection: {self.collection_name}")
    
    def collection_exists(self, collection_name: Optional[str] = None) -> bool:
        """
        Check if collection exists.
        
        Args:
            collection_name: Collection name (uses default if None)
        
        Returns:
            True if collection exists
        """
        name = collection_name or self.collection_name
        try:
            collections = self.client.get_collections().collections
            return any(c.name == name for c in collections)
        except Exception as e:
            logger.error(f"Failed to check collection existence: {e}")
            return False
    
    def create_collection(
        self, 
        collection_name: Optional[str] = None,
        dimension: Optional[int] = None,
        recreate: bool = False
    ) -> bool:
        """
        Create collection with specified configuration.
        
        Args:
            collection_name: Collection name (uses default if None)
            dimension: Vector dimension (uses config default if None)
            recreate: If True, delete existing collection before creating
        
        Returns:
            True if collection created successfully
        """
        name = collection_name or self.collection_name
        dim = dimension or self.dimension
        
        try:
            # Check if collection exists
            exists = self.collection_exists(name)
            
            if exists and recreate:
                logger.info(f"Deleting existing collection: {name}")
                self.client.delete_collection(collection_name=name)
                exists = False
            
            if not exists:
                logger.info(f"Creating collection: {name} (dimension: {dim})")
                self.client.create_collection(
                    collection_name=name,
                    vectors_config=VectorParams(
                        size=dim,
                        distance=Distance.COSINE
                    )
                )
                logger.info(f"Collection created successfully: {name}")
                return True
            else:
                logger.info(f"Collection already exists: {name}")
                return True
                
        except Exception as e:
            logger.error(f"Failed to create collection: {e}")
            raise
    
    def upsert_chunks(
        self, 
        chunks_with_embeddings: List[dict],
        collection_name: Optional[str] = None,
        batch_size: int = 100
    ) -> Dict[str, Any]:
        """
        Insert or update chunks with embeddings in the collection.
        
        Args:
            chunks_with_embeddings: List of chunk dicts with 'embedding' field
            collection_name: Collection name (uses default if None)
            batch_size: Number of points to upsert per batch
        
        Returns:
            Dictionary with statistics (total_chunks, success_count, failed_count)
        """
        name = collection_name or self.collection_name
        
        if not chunks_with_embeddings:
            logger.warning("No chunks provided for upserting")
            return {"total_chunks": 0, "success_count": 0, "failed_count": 0}
        
        # Prepare points
        points = []
        failed_count = 0
        
        for chunk in chunks_with_embeddings:
            try:
                # Extract embedding
                embedding = chunk.get("embedding")
                if not embedding:
                    logger.warning(f"Chunk {chunk.get('chunk_id', 'unknown')} has no embedding, skipping")
                    failed_count += 1
                    continue
                
                # Create payload (all fields except embedding)
                payload = {k: v for k, v in chunk.items() if k != "embedding"}
                
                # Generate UUID from chunk_id for consistent IDs
                chunk_id_str = chunk.get("chunk_id", str(uuid.uuid4()))
                # Store original chunk_id in payload
                payload["chunk_id"] = chunk_id_str
                
                # Generate deterministic UUID from chunk_id string
                import hashlib
                chunk_hash = hashlib.md5(chunk_id_str.encode()).hexdigest()
                point_id = uuid.UUID(chunk_hash)
                
                # Create point
                point = PointStruct(
                    id=point_id,
                    vector=embedding,
                    payload=payload
                )
                points.append(point)
                
            except Exception as e:
                logger.error(f"Failed to prepare chunk {chunk.get('chunk_id', 'unknown')}: {e}")
                failed_count += 1
        
        if not points:
            logger.error("No valid points to upsert")
            return {
                "total_chunks": len(chunks_with_embeddings),
                "success_count": 0,
                "failed_count": failed_count
            }
        
        # Upsert in batches
        logger.info(f"Upserting {len(points)} points to collection {name} (batch size: {batch_size})")
        success_count = 0
        
        try:
            from tqdm import tqdm
            use_progress = True
        except ImportError:
            use_progress = False
        
        iterator = range(0, len(points), batch_size)
        if use_progress:
            iterator = tqdm(iterator, desc="Upserting chunks", unit="batch")
        
        for i in iterator:
            batch = points[i:i + batch_size]
            try:
                self.client.upsert(
                    collection_name=name,
                    points=batch
                )
                success_count += len(batch)
            except Exception as e:
                logger.error(f"Failed to upsert batch {i // batch_size + 1}: {e}")
                failed_count += len(batch)
        
        logger.info(f"Upsert complete: {success_count} succeeded, {failed_count} failed")
        
        return {
            "total_chunks": len(chunks_with_embeddings),
            "success_count": success_count,
            "failed_count": failed_count
        }
    
    def search(
        self,
        query_vector: List[float],
        top_k: int = 10,
        collection_name: Optional[str] = None,
        filters: Optional[Dict] = None
    ) -> List[Dict[str, Any]]:
        """
        Search for similar vectors in the collection.
        
        Args:
            query_vector: Query embedding vector
            top_k: Number of results to return
            collection_name: Collection name (uses default if None)
            filters: Optional filters (e.g., {'chunk_type': 'text', 'page_start': {'gte': 10}})
        
        Returns:
            List of search results with score and payload
        """
        name = collection_name or self.collection_name
        
        try:
            # Build filter if provided
            query_filter = None
            if filters:
                query_filter = self._build_filter(filters)
            
            # Perform search - support both old and new qdrant-client API
            try:
                # Try new API (1.7.0+)
                results = self.client.query_points(
                    collection_name=name,
                    query=query_vector,
                    limit=top_k,
                    query_filter=query_filter
                )
                # Format results from new API
                formatted_results = []
                for result in results.points:
                    formatted_results.append({
                        "id": result.id,
                        "score": result.score,
                        "payload": result.payload
                    })
            except (AttributeError, TypeError):
                # Fall back to old API (<1.7.0)
                results = self.client.search(
                    collection_name=name,
                    query_vector=query_vector,
                    limit=top_k,
                    query_filter=query_filter
                )
                # Format results from old API
                formatted_results = []
                for result in results:
                    formatted_results.append({
                        "id": result.id,
                        "score": result.score,
                        "payload": result.payload
                    })
            
            logger.debug(f"Search returned {len(formatted_results)} results")
            return formatted_results
            
        except Exception as e:
            logger.error(f"Search failed: {e}")
            raise
    
    def _build_filter(self, filters: Dict) -> Filter:
        """
        Build Qdrant filter from dictionary specification.
        
        Args:
            filters: Filter specification (e.g., {'chunk_type': 'text', 'page_start': {'gte': 10}})
        
        Returns:
            Qdrant Filter object
        """
        conditions = []
        
        for key, value in filters.items():
            if isinstance(value, dict):
                # Range filter
                if "gte" in value or "lte" in value or "gt" in value or "lt" in value:
                    conditions.append(
                        FieldCondition(
                            key=key,
                            range=Range(
                                gte=value.get("gte"),
                                lte=value.get("lte"),
                                gt=value.get("gt"),
                                lt=value.get("lt")
                            )
                        )
                    )
            else:
                # Match filter
                conditions.append(
                    FieldCondition(
                        key=key,
                        match=MatchValue(value=value)
                    )
                )
        
        return Filter(must=conditions) if conditions else None
    
    def delete_collection(self, collection_name: Optional[str] = None) -> bool:
        """
        Delete a collection.
        
        Args:
            collection_name: Collection name (uses default if None)
        
        Returns:
            True if deletion successful
        """
        name = collection_name or self.collection_name
        
        try:
            logger.info(f"Deleting collection: {name}")
            self.client.delete_collection(collection_name=name)
            logger.info(f"Collection deleted: {name}")
            return True
        except Exception as e:
            logger.error(f"Failed to delete collection: {e}")
            raise
    
    def get_collection_info(self, collection_name: Optional[str] = None) -> Dict[str, Any]:
        """
        Get information about a collection.
        
        Args:
            collection_name: Collection name (uses default if None)
        
        Returns:
            Dictionary with collection information
        """
        name = collection_name or self.collection_name
        
        try:
            info = self.client.get_collection(collection_name=name)
            return {
                "name": name,
                "vectors_count": getattr(info, 'vectors_count', info.points_count),
                "points_count": info.points_count,
                "status": info.status,
                "config": {
                    "params": {
                        "vectors": {
                            "size": info.config.params.vectors.size,
                            "distance": info.config.params.vectors.distance.name
                        }
                    }
                }
            }
        except Exception as e:
            logger.error(f"Failed to get collection info: {e}")
            raise
    
    def scroll_all(
        self, 
        collection_name: Optional[str] = None,
        batch_size: int = 100
    ) -> List[Dict[str, Any]]:
        """
        Retrieve all points from a collection.
        
        Args:
            collection_name: Collection name (uses default if None)
            batch_size: Number of points to retrieve per scroll request
        
        Returns:
            List of all points with id, vector, and payload
        """
        name = collection_name or self.collection_name
        
        try:
            all_points = []
            offset = None
            
            while True:
                results, next_offset = self.client.scroll(
                    collection_name=name,
                    limit=batch_size,
                    offset=offset,
                    with_vectors=True,
                    with_payload=True
                )
                
                for point in results:
                    all_points.append({
                        "id": point.id,
                        "vector": point.vector,
                        "payload": point.payload
                    })
                
                if next_offset is None:
                    break
                
                offset = next_offset
            
            logger.info(f"Retrieved {len(all_points)} points from collection {name}")
            return all_points
            
        except Exception as e:
            logger.error(f"Failed to scroll collection: {e}")
            raise


def create_vector_store(config=None):
    """
    Factory function to create QdrantStore instance.
    
    Args:
        config: Settings object (uses global settings if None)
    
    Returns:
        QdrantStore instance
    """
    if config is None:
        from app.core.config import settings
        config = settings
    
    return QdrantStore(config)
