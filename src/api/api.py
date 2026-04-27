"""
FastAPI application for the RAG system.
Provides RESTful endpoints for document upload, querying, and user management.
"""

import os
import sys
from pathlib import Path
from typing import List, Dict, Any, Optional
from fastapi import FastAPI, HTTPException, UploadFile, File, Form, Depends
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import json

# Add project root to path
project_root = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(project_root))

from src.api.ragsystem import RAGSystem
from src.backend.db import authenticate_user, create_user, get_user_by_username

# Initialize FastAPI app
app = FastAPI(
    title="Legal Contract Intelligence API",
    description="RAG system for legal contract analysis",
    version="1.0.0"
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialize RAG system
rag_system = RAGSystem()


# Pydantic models
class QueryRequest(BaseModel):
    """Request model for queries."""
    query: str
    user_id: int
    n_results: int = 5


class QueryResponse(BaseModel):
    """Response model for queries."""
    answer: str
    sources: List[Dict[str, Any]]
    tokens_used: int


class LoginRequest(BaseModel):
    """Request model for login."""
    username: str
    password: str


class LoginResponse(BaseModel):
    """Response model for login."""
    success: bool
    user_id: Optional[int] = None
    username: Optional[str] = None
    message: str


class RegisterRequest(BaseModel):
    """Request model for registration."""
    username: str
    password: str
    email: Optional[str] = None


class DocumentUploadResponse(BaseModel):
    """Response model for document upload."""
    success: bool
    document_count: int
    message: str


# API Endpoints
@app.get("/")
async def root():
    """Root endpoint."""
    return {"message": "Legal Contract Intelligence API", "version": "1.0.0"}


@app.get("/health")
async def health_check():
    """Health check endpoint."""
    return {"status": "healthy"}


@app.post("/api/login", response_model=LoginResponse)
async def login(request: LoginRequest):
    """
    Authenticate a user.
    
    Args:
        request: Login credentials
        
    Returns:
        Login response with user info
    """
    user = authenticate_user(request.username, request.password)
    
    if user:
        return LoginResponse(
            success=True,
            user_id=user.id,
            username=user.username,
            message="Login successful"
        )
    else:
        return LoginResponse(
            success=False,
            message="Invalid username or password"
        )


@app.post("/api/register", response_model=LoginResponse)
async def register(request: RegisterRequest):
    """
    Register a new user.
    
    Args:
        request: Registration details
        
    Returns:
        Registration response
    """
    # Check if user exists
    existing_user = get_user_by_username(request.username)
    if existing_user:
        return LoginResponse(
            success=False,
            message="Username already exists"
        )
    
    # Create user
    try:
        user = create_user(request.username, request.password, request.email)
        return LoginResponse(
            success=True,
            user_id=user.id,
            username=user.username,
            message="Registration successful"
        )
    except Exception as e:
        return LoginResponse(
            success=False,
            message=f"Registration failed: {str(e)}"
        )


@app.post("/api/upload", response_model=DocumentUploadResponse)
async def upload_documents(
    files: List[UploadFile] = File(...),
    user_id: int = Form(...)
):
    """
    Upload and process legal documents.
    
    Args:
        files: List of uploaded files
        user_id: ID of the user uploading
        
    Returns:
        Upload response with document count
    """
    if not files:
        raise HTTPException(status_code=400, detail="No files provided")
    
    processed_count = 0
    
    for file in files:
        # Save uploaded file temporarily
        temp_path = Path(f"/tmp/{file.filename}")
        
        try:
            content = await file.read()
            temp_path.write_bytes(content)
            
            # Process document
            rag_system.add_document(str(temp_path))
            processed_count += 1
            
        except Exception as e:
            print(f"Error processing {file.filename}: {e}")
        finally:
            # Clean up temp file
            if temp_path.exists():
                temp_path.unlink()
    
    return DocumentUploadResponse(
        success=True,
        document_count=processed_count,
        message=f"Successfully processed {processed_count} documents"
    )


@app.post("/api/query", response_model=QueryResponse)
async def query_documents(request: QueryRequest):
    """
    Query the document repository.
    
    Args:
        request: Query with search term and parameters
        
    Returns:
        Query response with answer and sources
    """
    if not request.query.strip():
        raise HTTPException(status_code=400, detail="Query cannot be empty")
    
    try:
        answer, sources = rag_system.query(request.query, request.n_results)
        
        return QueryResponse(
            answer=answer,
            sources=sources,
            tokens_used=0  # Would be populated by LLM client
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Query failed: {str(e)}")


@app.get("/api/documents/count")
async def get_document_count():
    """
    Get the number of indexed documents.
    
    Returns:
        Document count
    """
    count = rag_system.get_document_count()
    return {"count": count}


@app.delete("/api/documents")
async def clear_documents():
    """
    Clear all indexed documents.
    
    Returns:
    Success message
    """
    rag_system.clear_documents()
    return {"message": "All documents cleared"}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)