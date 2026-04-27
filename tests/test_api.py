"""
API tests for the RAG system.
Tests the FastAPI endpoints for correctness and reliability.
"""

import os
import sys
from pathlib import Path
import pytest
from unittest.mock import Mock, patch, MagicMock

# Add project root to path
project_root = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(project_root))


# Test fixtures
@pytest.fixture
def mock_rag_system():
    """Mock RAG system for testing."""
    with patch("src.api.api.rag_system") as mock:
        mock.query.return_value = (
            "Test answer",
            [{"id": 1, "file": "test.pdf", "text": "Test text", "relevance": 0.9}]
        )
        mock.add_document.return_value = True
        mock.get_document_count.return_value = 5
        mock.clear_documents.return_value = None
        yield mock


@pytest.fixture
def mock_authenticate():
    """Mock authentication for testing."""
    with patch("src.api.api.authenticate_user") as mock:
        mock.return_value = Mock(
            id=1,
            username="testuser",
            password_hash="hashed_password",
            email="test@example.com"
        )
        yield mock


# Test cases
class TestLoginEndpoint:
    """Test login API endpoint."""
    
    def test_login_success(self, mock_authenticate):
        """Test successful login."""
        from src.api.api import login
        from src.api.api import LoginRequest
        
        request = LoginRequest(username="testuser", password="password123")
        response = login(request)
        
        assert response.success is True
        assert response.user_id is not None
        assert response.username == "testuser"
    
    def test_login_failure(self, mock_authenticate):
        """Test failed login with invalid credentials."""
        from src.api.api import authenticate_user
        from src.api.api import LoginRequest
        
        # Override mock for failure case
        with patch("src.api.api.authenticate_user", return_value=None):
            request = LoginRequest(username="invalid", password="wrong")
            response = login(request)
            
            assert response.success is False
            assert "Invalid" in response.message


class TestRegisterEndpoint:
    """Test registration API endpoint."""
    
    def test_register_success(self):
        """Test successful registration."""
        with patch("src.api.api.get_user_by_username", return_value=None):
            with patch("src.api.api.create_user") as mock_create:
                mock_create.return_value = Mock(
                    id=2,
                    username="newuser",
                    email="new@example.com"
                )
                
                from src.api.api import register
                from src.api.api import RegisterRequest
                
                request = RegisterRequest(
                    username="newuser",
                    password="password123",
                    email="new@example.com"
                )
                response = register(request)
                
                assert response.success is True
                assert response.username == "newuser"
    
    def test_register_duplicate_username(self):
        """Test registration with existing username."""
        with patch("src.api.api.get_user_by_username") as mock_get:
            mock_get.return_value = Mock(id=1, username="existing")
            
            from src.api.api import register
            from src.api.api import RegisterRequest
            
            request = RegisterRequest(
                username="existing",
                password="password123"
            )
            response = register(request)
            
            assert response.success is False
            assert "exists" in response.message.lower()


class TestQueryEndpoint:
    """Test query API endpoint."""
    
    def test_query_success(self, mock_rag_system):
        """Test successful query."""
        from src.api.api import query_documents
        from src.api.api import QueryRequest
        
        request = QueryRequest(query="What are the terms?", user_id=1, n_results=5)
        response = query_documents(request)
        
        assert response.answer == "Test answer"
        assert len(response.sources) > 0
        assert response.sources[0]["file"] == "test.pdf"
    
    def test_query_empty(self, mock_rag_system):
        """Test query with empty string."""
        from src.api.api import query_documents
        from src.api.api import QueryRequest
        from fastapi import HTTPException
        
        request = QueryRequest(query="", user_id=1)
        
        with pytest.raises(HTTPException):
            query_documents(request)


class TestDocumentUpload:
    """Test document upload endpoint."""
    
    @pytest.mark.asyncio
    async def test_upload_success(self, mock_rag_system):
        """Test successful document upload."""
        from fastapi import UploadFile
        from io import BytesIO
        
        # Create mock file
        file_content = b"Test PDF content"
        file = UploadFile(
            file=BytesIO(file_content),
            filename="test.pdf"
        )
        
        # Mock file operations
        with patch("pathlib.Path.write_bytes") as mock_write:
            with patch("pathlib.Path.unlink"):
                with patch("src.api.api.rag_system") as mock_system:
                    mock_system.add_document.return_value = True
                    
                    from src.api.api import upload_documents
                    
                    # Note: This is a simplified test
                    # Full test would require proper async handling


class TestHealthCheck:
    """Test health check endpoint."""
    
    def test_health_endpoint(self):
        """Test health check returns healthy status."""
        from src.api.api import health_check
        
        response = health_check()
        
        assert response["status"] == "healthy"


class TestDocumentCount:
    """Test document count endpoint."""
    
    def test_get_count(self, mock_rag_system):
        """Test getting document count."""
        from src.api.api import get_document_count
        
        response = get_document_count()
        
        assert response["count"] == 5


class TestClearDocuments:
    """Test clear documents endpoint."""
    
    def test_clear(self, mock_rag_system):
        """Test clearing all documents."""
        from src.api.api import clear_documents
        
        response = clear_documents()
        
        assert "cleared" in response["message"].lower()


# Run tests
if __name__ == "__main__":
    pytest.main([__file__, "-v"])