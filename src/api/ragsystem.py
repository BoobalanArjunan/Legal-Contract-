"""
RAG System orchestration module.
Coordinates the full pipeline: document processing, embedding, retrieval, and LLM generation.
"""

import os
import sys
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple

# Add project root to path
project_root = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(project_root))

from src.data_processing.contract_parser import ContractParser
from src.vector_store.vector_db import VectorDatabase
from src.external_services.check_groq_api import LLMClient
from config.settings import APP_CONFIG


class RAGSystem:
    """Main RAG system orchestrator."""
    
    def __init__(self, collection_name: str = "contracts"):
        """
        Initialize the RAG system.
        
        Args:
            collection_name: Name of the vector database collection
        """
        self.collection_name = collection_name
        self.parser = ContractParser(
            chunk_size=APP_CONFIG["chunk_size"],
            chunk_overlap=APP_CONFIG["chunk_overlap"]
        )
        self.vector_db = VectorDatabase(collection_name)
        self.llm_client = LLMClient()
    
    def add_document(self, file_path: str) -> bool:
        """
        Add a document to the RAG system.
        
        Args:
            file_path: Path to the document file
            
        Returns:
            True if successful
        """
        try:
            # Parse the document
            chunks = self.parser.parse_contract(file_path)
            
            if not chunks:
                print(f"No chunks extracted from {file_path}")
                return False
            
            # Add to vector database
            self.vector_db.add_documents(chunks)
            
            print(f"Added {len(chunks)} chunks from {file_path}")
            return True
            
        except Exception as e:
            print(f"Error adding document: {e}")
            return False
    
    def add_documents(self, file_paths: List[str]) -> int:
        """
        Add multiple documents to the RAG system.
        
        Args:
            file_paths: List of file paths
            
        Returns:
            Number of successfully added documents
        """
        success_count = 0
        
        for file_path in file_paths:
            if self.add_document(file_path):
                success_count += 1
        
        return success_count
    
    def query(self, query_text: str, n_results: int = 5) -> Tuple[str, List[Dict[str, Any]]]:
        """
        Query the RAG system.
        
        Args:
            query_text: The user's query
            n_results: Number of documents to retrieve
            
        Returns:
            Tuple of (answer, sources)
        """
        # Step 1: Retrieve relevant documents
        documents, distances, metadatas = self.vector_db.similarity_search(
            query_text, n_results
        )
        
        if not documents:
            return "No relevant documents found. Please upload documents first.", []
        
        # Step 2: Build context from retrieved documents
        context = self._build_context(documents, metadatas)
        
        # Step 3: Generate answer using LLM
        answer, tokens = self.llm_client.generate_response(
            prompt=query_text,
            context=context
        )
        
        # Step 4: Prepare sources for display
        sources = self._prepare_sources(documents, metadatas, distances)
        
        return answer, sources
    
    def _build_context(self, documents: List[str], metadatas: List[Dict]) -> str:
        """
        Build context string from retrieved documents.
        
        Args:
            documents: List of document texts
            metadatas: List of metadata dictionaries
            
        Returns:
            Context string
        """
        context_parts = []
        
        for i, (doc, meta) in enumerate(zip(documents, metadatas)):
            source = meta.get("source_file", f"Document {i+1}")
            context_parts.append(f"[{source}]\n{doc}")
        
        return "\n\n".join(context_parts)
    
    def _prepare_sources(self, documents: List[str], metadatas: List[Dict],
                         distances: List[float]) -> List[Dict[str, Any]]:
        """
        Prepare source information for display.
        
        Args:
            documents: List of document texts
            metadatas: List of metadata dictionaries
            distances: List of similarity distances
            
        Returns:
            List of source dictionaries
        """
        sources = []
        
        for i, (doc, meta, dist) in enumerate(zip(documents, metadatas, distances)):
            source = {
                "id": i + 1,
                "file": meta.get("source_file", "Unknown"),
                "text": doc[:500] + "..." if len(doc) > 500 else doc,
                "relevance": 1 - dist,  # Convert distance to relevance score
            }
            sources.append(source)
        
        return sources
    
    def get_document_count(self) -> int:
        """
        Get the number of indexed documents.
        
        Returns:
            Document count
        """
        return self.vector_db.get_collection_count()
    
    def clear_documents(self):
        """Clear all indexed documents."""
        self.vector_db.delete_collection()
        # Reinitialize collection
        self.vector_db = VectorDatabase(self.collection_name)
    
    def check_health(self) -> Dict[str, Any]:
        """
        Check the health of all system components.
        
        Returns:
            Health status dictionary
        """
        health = {
            "vector_db": "unknown",
            "llm_client": "unknown",
        }
        
        # Check vector database
        try:
            count = self.vector_db.get_collection_count()
            health["vector_db"] = f"healthy (documents: {count})"
        except Exception as e:
            health["vector_db"] = f"error: {str(e)}"
        
        # Check LLM client
        try:
            is_valid, message = self.llm_client.check_api_connection()
            health["llm_client"] = "healthy" if is_valid else f"error: {message}"
        except Exception as e:
            health["llm_client"] = f"error: {str(e)}"
        
        return health


def create_rag_system(collection_name: str = "contracts") -> RAGSystem:
    """
    Convenience function to create a RAG system.
    
    Args:
        collection_name: Name of the collection
        
    Returns:
        RAGSystem instance
    """
    return RAGSystem(collection_name)


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="RAG System CLI")
    parser.add_argument("command", choices=["add", "query", "health", "clear"],
                        help="Command to run")
    parser.add_argument("--file", help="File to add")
    parser.add_argument("--query", help="Query text")
    parser.add_argument("--n-results", type=int, default=5, help="Number of results")
    
    args = parser.parse_args()
    
    rag = create_rag_system()
    
    if args.command == "add":
        if not args.file:
            print("Error: --file required")
            sys.exit(1)
        
        success = rag.add_document(args.file)
        print(f"Document added: {success}")
    
    elif args.command == "query":
        if not args.query:
            print("Error: --query required")
            sys.exit(1)
        
        answer, sources = rag.query(args.query, args.n_results)
        
        print(f"\nAnswer:\n{answer}\n")
        print("Sources:")
        for source in sources:
            print(f"  - {source['file']} (relevance: {source['relevance']:.2f})")
    
    elif args.command == "health":
        health = rag.check_health()
        print("System Health:")
        for component, status in health.items():
            print(f"  {component}: {status}")
    
    elif args.command == "clear":
        rag.clear_documents()
        print("All documents cleared")