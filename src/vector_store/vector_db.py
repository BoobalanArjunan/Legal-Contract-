"""
Vector database module for storing and retrieving document embeddings.
Supports ChromaDB as the vector store backend.
"""

import os
import sys
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple
import json

# Add project root to path
project_root = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(project_root))

from config.settings import VECTOR_DB_CONFIG, EMBEDDING_CONFIG
from src.embedding.embeddings import EmbeddingGenerator, create_embedding, create_embeddings


class VectorDatabase:
    """Vector database for storing and retrieving document embeddings."""
    
    def __init__(self, collection_name: str = "contracts"):
        """
        Initialize the vector database.
        
        Args:
            collection_name: Name of the collection to use
        """
        self.collection_name = collection_name
        self.embedding_generator = EmbeddingGenerator()
        self.client = None
        self.collection = None
        self._initialize()
    
    def _initialize(self):
        """Initialize the ChromaDB client."""
        try:
            import chromadb
            from chromadb.config import Settings
            
            # Create persistent client
            self.client = chromadb.PersistentClient(
                path=VECTOR_DB_CONFIG["path"]
            )
            
            # Get or create collection
            self.collection = self.client.get_or_create_collection(
                name=self.collection_name,
                metadata={"description": "Legal contract embeddings"}
            )
        except ImportError:
            print("Warning: chromadb not installed. Using in-memory fallback.")
            self.client = None
            self.collection = None
        except Exception as e:
            print(f"Error initializing ChromaDB: {e}")
            self.client = None
            self.collection = None
    
    def add_documents(self, documents: List[Dict[str, Any]], 
                      ids: Optional[List[str]] = None) -> bool:
        """
        Add documents to the vector database.
        
        Args:
            documents: List of document dictionaries with 'text' and metadata
            ids: Optional list of IDs (generated if not provided)
            
        Returns:
            True if successful
        """
        if self.collection is None:
            return self._add_documents_fallback(documents, ids)
        
        # Extract texts and metadata
        texts = [doc["text"] for doc in documents]
        metadatas = []
        for doc in documents:
            meta = {k: v for k, v in doc.items() if k != "text"}
            metadatas.append(meta)
        
        # Generate IDs if not provided
        if ids is None:
            ids = [f"doc_{i}" for i in range(len(documents))]
        
        # Generate embeddings
        embeddings = create_embeddings(texts)
        
        # Add to collection
        self.collection.add(
            ids=ids,
            embeddings=embeddings,
            documents=texts,
            metadatas=metadatas
        )
        
        return True
    
    def similarity_search(self, query: str, n_results: int = 5) -> Tuple[List[str], List[float], List[Dict]]:
        """
        Search for similar documents.
        
        Args:
            query: Query text
            n_results: Number of results to return
            
        Returns:
            Tuple of (documents, distances, metadatas)
        """
        if self.collection is None:
            return self._similarity_search_fallback(query, n_results)
        
        # Generate query embedding
        query_embedding = create_embedding(query)
        
        # Search
        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=n_results
        )
        
        documents = results.get("documents", [[]])[0]
        distances = results.get("distances", [[]])[0]
        metadatas = results.get("metadatas", [[]])[0]
        
        return documents, distances, metadatas
    
    def get_document_by_id(self, doc_id: str) -> Optional[Dict[str, Any]]:
        """
        Get a document by ID.
        
        Args:
            doc_id: Document ID
            
        Returns:
            Document dictionary or None
        """
        if self.collection is None:
            return None
        
        try:
            result = self.collection.get(ids=[doc_id])
            if result["documents"]:
                doc = {"text": result["documents"][0]}
                doc.update(result["metadatas"][0])
                return doc
        except:
            pass
        return None
    
    def delete_document(self, doc_id: str) -> bool:
        """
        Delete a document by ID.
        
        Args:
            doc_id: Document ID
            
        Returns:
            True if successful
        """
        if self.collection is None:
            return False
        
        try:
            self.collection.delete(ids=[doc_id])
            return True
        except:
            return False
    
    def delete_collection(self) -> bool:
        """
        Delete the entire collection.
        
        Returns:
            True if successful
        """
        if self.client is None:
            return False
        
        try:
            self.client.delete_collection(self.collection_name)
            return True
        except:
            return False
    
    def get_collection_count(self) -> int:
        """
        Get the number of documents in the collection.
        
        Returns:
            Document count
        """
        if self.collection is None:
            return 0
        return self.collection.count()
    
    # Fallback methods for when ChromaDB is not available
    def _add_documents_fallback(self, documents: List[Dict[str, Any]], 
                                 ids: Optional[List[str]] = None) -> bool:
        """Fallback in-memory storage."""
        if not hasattr(self, "_fallback_docs"):
            self._fallback_docs = []
        
        if ids is None:
            ids = [f"doc_{i}" for i in range(len(documents))]
        
        for i, doc in enumerate(documents):
            doc_with_id = {"id": ids[i], **doc}
            self._fallback_docs.append(doc_with_id)
        
        return True
    
    def _similarity_search_fallback(self, query: str, n_results: int) -> Tuple[List, List, List]:
        """Fallback search using simple text matching."""
        if not hasattr(self, "_fallback_docs"):
            return [], [], []
        
        # Simple keyword matching as fallback
        query_words = set(query.lower().split())
        scored_docs = []
        
        for doc in self._fallback_docs:
            doc_words = set(doc.get("text", "").lower().split())
            overlap = len(query_words & doc_words)
            score = overlap / max(len(query_words), 1)
            scored_docs.append((score, doc))
        
        # Sort by score and take top N
        scored_docs.sort(key=lambda x: x[0], reverse=True)
        top_docs = scored_docs[:n_results]
        
        documents = [doc[1].get("text", "") for doc in top_docs]
        distances = [1 - doc[0] for doc in top_docs]  # Convert score to distance
        metadatas = [{k: v for k, v in doc[1].items() if k not in ["text", "id"]} 
                      for doc in top_docs]
        
        return documents, distances, metadatas


def create_vector_db(collection_name: str = "contracts") -> VectorDatabase:
    """
    Convenience function to create a vector database.
    
    Args:
        collection_name: Name of the collection
        
    Returns:
        VectorDatabase instance
    """
    return VectorDatabase(collection_name)


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Vector database management")
    parser.add_argument("command", choices=["add", "search", "count", "delete"],
                        help="Command to run")
    parser.add_argument("--collection", default="contracts", help="Collection name")
    parser.add_argument("--file", help="File to add (JSON)")
    parser.add_argument("--query", help="Query for search")
    parser.add_argument("--n-results", type=int, default=5, help="Number of results")
    
    args = parser.parse_args()
    
    db = create_vector_db(args.collection)
    
    if args.command == "add":
        if not args.file:
            print("Error: --file required for add command")
            sys.exit(1)
        
        with open(args.file) as f:
            documents = json.load(f)
        
        db.add_documents(documents)
        print(f"Added {len(documents)} documents")
    
    elif args.command == "search":
        if not args.query:
            print("Error: --query required for search command")
            sys.exit(1)
        
        docs, distances, metadatas = db.similarity_search(args.query, args.n_results)
        
        for i, (doc, dist, meta) in enumerate(zip(docs, distances, metadatas)):
            print(f"\n--- Result {i+1} (distance: {dist:.4f}) ---")
            print(f"Source: {meta.get('source_file', 'unknown')}")
            print(doc[:200] + "...")
    
    elif args.command == "count":
        print(f"Collection count: {db.get_collection_count()}")
    
    elif args.command == "delete":
        db.delete_collection()
        print(f"Collection '{args.collection}' deleted")