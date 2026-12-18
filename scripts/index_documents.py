"""
Document indexing script for Construction-RAG system.
Loads chunks from JSON, generates embeddings, and indexes to Qdrant.

Usage:
    python scripts/index_documents.py --chunks storage/processed/chunks.json --collection construction_docs
"""

import argparse
import json
import logging
import sys
import time
from pathlib import Path

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))

from app.core.config import settings
from app.embedding.jina_embedding import create_embedder
from app.vector_store.qdrant_store import create_vector_store

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def load_chunks(chunks_file: str) -> list:
    """
    Load chunks from JSON file.
    
    Args:
        chunks_file: Path to chunks JSON file
    
    Returns:
        List of chunk dictionaries
    """
    chunks_path = Path(chunks_file)
    
    # If path is relative, resolve it from the backend directory
    if not chunks_path.is_absolute():
        backend_dir = Path(__file__).parent.parent
        chunks_path = backend_dir / chunks_path
    
    if not chunks_path.exists():
        logger.error(f"Chunks file not found: {chunks_path}")
        logger.error(f"Current working directory: {Path.cwd()}")
        logger.error(f"Script directory: {Path(__file__).parent.parent}")
        sys.exit(1)
    
    logger.info(f"Loading chunks from: {chunks_file}")
    
    try:
        with open(chunks_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        # Handle both formats:
        # 1. Direct array: [chunk1, chunk2, ...]
        # 2. Object with chunks field: {chunks: [...], metadata: ...}
        if isinstance(data, list):
            chunks = data
        elif isinstance(data, dict) and 'chunks' in data:
            chunks = data['chunks']
        else:
            logger.error(f"Invalid chunks file format. Expected list or dict with 'chunks' field")
            sys.exit(1)
        
        logger.info(f"Loaded {len(chunks)} chunks")
        return chunks
    
    except Exception as e:
        logger.error(f"Failed to load chunks: {e}")
        sys.exit(1)


def generate_chunk_ids(chunks: list) -> list:
    """
    Generate deterministic chunk_id for chunks that don't have one.
    Uses section_id as base, falls back to document_id + index.
    
    Args:
        chunks: List of chunk dictionaries
    
    Returns:
        List of chunks with chunk_id field added
    """
    logger.info("Generating chunk IDs...")
    
    generated_count = 0
    
    for idx, chunk in enumerate(chunks):
        if 'chunk_id' not in chunk or not chunk['chunk_id']:
            # Try to use section_id
            if 'section_id' in chunk and chunk['section_id']:
                chunk['chunk_id'] = chunk['section_id']
            else:
                # Fallback to document_id + index
                doc_id = chunk.get('metadata', {}).get('document_id', 'unknown')
                chunk['chunk_id'] = f"{doc_id}_c{idx:05d}"
            
            generated_count += 1
    
    if generated_count > 0:
        logger.info(f"Generated {generated_count} chunk IDs")
    else:
        logger.info("All chunks already have IDs")
    
    return chunks


def validate_chunks(chunks: list) -> bool:
    """
    Validate that chunks have required fields.
    
    Args:
        chunks: List of chunk dictionaries
    
    Returns:
        True if validation passed
    """
    required_fields = ['chunk_id', 'content']
    
    for i, chunk in enumerate(chunks):
        for field in required_fields:
            if field not in chunk:
                logger.warning(f"Chunk {i} missing required field: {field}")
                return False
        
        if not chunk['content'].strip():
            logger.warning(f"Chunk {i} has empty content")
    
    logger.info("Chunk validation passed")
    return True


def print_statistics(chunks: list):
    """
    Print statistics about chunks.
    
    Args:
        chunks: List of chunk dictionaries
    """
    total = len(chunks)
    
    # Count by type
    type_counts = {}
    for chunk in chunks:
        chunk_type = chunk.get('chunk_type', 'unknown')
        type_counts[chunk_type] = type_counts.get(chunk_type, 0) + 1
    
    logger.info("Chunk statistics:")
    logger.info(f"  Total chunks: {total}")
    for chunk_type, count in sorted(type_counts.items()):
        logger.info(f"    {chunk_type}: {count}")


def main():
    """Main indexing function."""
    parser = argparse.ArgumentParser(
        description='Index documents to Qdrant vector database'
    )
    parser.add_argument(
        '--chunks',
        default='storage/processed/chunks.json',
        help='Path to chunks JSON file (default: storage/processed/chunks.json)'
    )
    parser.add_argument(
        '--collection',
        default=None,
        help=f'Collection name (default: {settings.QDRANT_COLLECTION})'
    )
    parser.add_argument(
        '--recreate',
        action='store_true',
        help='Recreate collection (delete if exists)'
    )
    parser.add_argument(
        '--batch-size',
        type=int,
        default=32,
        help='Embedding batch size (default: 32)'
    )
    
    args = parser.parse_args()
    
    # Update settings if collection specified
    collection_name = args.collection or settings.QDRANT_COLLECTION
    
    logger.info("=" * 60)
    logger.info("Construction-RAG Document Indexing")
    logger.info("=" * 60)
    logger.info(f"Chunks file: {args.chunks}")
    logger.info(f"Collection: {collection_name}")
    logger.info(f"Embedding mode: {'Local' if settings.JINA_USE_LOCAL else 'API'}")
    logger.info(f"Batch size: {args.batch_size}")
    logger.info(f"Recreate collection: {args.recreate}")
    logger.info("=" * 60)
    
    start_time = time.time()
    
    try:
        # Step 1: Load chunks
        logger.info("\n[Step 1/5] Loading chunks...")
        chunks = load_chunks(args.chunks)
        
        # Generate chunk IDs if missing
        chunks = generate_chunk_ids(chunks)
        
        # Validate chunks
        if not validate_chunks(chunks):
            logger.error("Chunk validation failed")
            sys.exit(1)
        
        # Print statistics
        print_statistics(chunks)
        
        # Step 2: Initialize embedder
        logger.info("\n[Step 2/5] Initializing embedding model...")
        embedder = create_embedder()
        logger.info(f"Embedder initialized: {embedder.model} (dimension: {embedder.dimension})")
        
        # Step 3: Initialize vector store
        logger.info("\n[Step 3/5] Connecting to Qdrant...")
        vector_store = create_vector_store()
        logger.info(f"Connected to Qdrant: {settings.qdrant_url}")
        
        # Create or recreate collection
        if args.recreate:
            logger.info(f"Recreating collection: {collection_name}")
        else:
            logger.info(f"Ensuring collection exists: {collection_name}")
        
        vector_store.create_collection(
            collection_name=collection_name,
            recreate=args.recreate
        )
        
        # Step 4: Generate embeddings
        logger.info("\n[Step 4/5] Generating embeddings...")
        
        # Update batch size from args
        embedder.batch_size = args.batch_size
        
        # Run embedding asynchronously
        import asyncio
        chunks_with_embeddings = asyncio.run(
            embedder.embed_chunks(chunks, show_progress=True)
        )
        
        # Count successful embeddings
        embedded_count = sum(1 for c in chunks_with_embeddings if 'embedding' in c)
        logger.info(f"Generated {embedded_count} embeddings")
        
        if embedded_count == 0:
            logger.error("No embeddings generated")
            sys.exit(1)
        
        # Step 5: Index to Qdrant
        logger.info("\n[Step 5/5] Indexing to Qdrant...")
        result = vector_store.upsert_chunks(
            chunks_with_embeddings=chunks_with_embeddings,
            collection_name=collection_name,
            batch_size=100
        )
        
        # Calculate elapsed time
        elapsed_time = time.time() - start_time
        
        # Get collection info
        collection_info = vector_store.get_collection_info(collection_name)
        
        # Print final statistics
        logger.info("\n" + "=" * 60)
        logger.info("Indexing Complete!")
        logger.info("=" * 60)
        logger.info(f"Total chunks processed: {result['total_chunks']}")
        logger.info(f"Successfully indexed: {result['success_count']}")
        logger.info(f"Failed: {result['failed_count']}")
        logger.info(f"Time elapsed: {elapsed_time:.2f} seconds")
        logger.info(f"Average speed: {result['success_count'] / elapsed_time:.2f} chunks/sec")
        logger.info(f"\nCollection info:")
        logger.info(f"  Name: {collection_info['name']}")
        logger.info(f"  Points count: {collection_info['points_count']}")
        logger.info(f"  Vectors count: {collection_info['vectors_count']}")
        logger.info(f"  Status: {collection_info['status']}")
        logger.info("=" * 60)
        
        if result['failed_count'] > 0:
            logger.warning(f"\nWarning: {result['failed_count']} chunks failed to index")
            sys.exit(1)
        
        logger.info("\n✓ Indexing completed successfully!")
        sys.exit(0)
        
    except KeyboardInterrupt:
        logger.info("\n\nIndexing interrupted by user")
        sys.exit(1)
    
    except Exception as e:
        logger.error(f"\n\nIndexing failed: {e}", exc_info=True)
        sys.exit(1)


if __name__ == "__main__":
    main()
