"""
Database tests for the RAG system.
Tests PostgreSQL database integrity and user management functions.
"""

import os
import sys
from pathlib import Path
import pytest
from unittest.mock import Mock, patch, MagicMock
from datetime import datetime, timedelta

# Add project root to path
project_root = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(project_root))


# Test fixtures
@pytest.fixture
def mock_session():
    """Mock database session."""
    with patch("src.backend.db.get_session") as mock:
        session = MagicMock()
        mock.return_value = session
        yield session


@pytest.fixture
def mock_user():
    """Mock user object."""
    return Mock(
        id=1,
        username="testuser",
        password_hash="5e884898da28047151d0e56f8dc6292773603d0d6aabbdd62a11ef721d1542d8",
        email="test@example.com",
        created_at=datetime.utcnow(),
        last_login=None,
        is_active=True,
        is_admin=False
    )


# Test cases
class TestPasswordHashing:
    """Test password hashing functions."""
    
    def test_hash_password(self):
        """Test password hashing."""
        from src.backend.db import hash_password
        
        password = "testpassword"
        hashed = hash_password(password)
        
        assert isinstance(hashed, str)
        assert len(hashed) == 64  # SHA-256 produces 64 hex characters
    
    def test_hash_consistency(self):
        """Test that same password produces same hash."""
        from src.backend.db import hash_password
        
        password = "testpassword"
        hash1 = hash_password(password)
        hash2 = hash_password(password)
        
        assert hash1 == hash2
    
    def test_verify_password_correct(self):
        """Test verifying correct password."""
        from src.backend.db import hash_password, verify_password
        
        password = "testpassword"
        hashed = hash_password(password)
        
        assert verify_password(password, hashed) is True
    
    def test_verify_password_incorrect(self):
        """Test verifying incorrect password."""
        from src.backend.db import hash_password, verify_password
        
        password = "testpassword"
        wrong_password = "wrongpassword"
        hashed = hash_password(password)
        
        assert verify_password(wrong_password, hashed) is False


class TestUserCreation:
    """Test user creation functions."""
    
    @patch("src.backend.db.get_session")
    def test_create_user(self, mock_get_session):
        """Test creating a new user."""
        session = MagicMock()
        mock_get_session.return_value = session
        
        # Mock the user returned after commit
        mock_user = Mock(
            id=1,
            username="newuser",
            email="new@example.com"
        )
        session.add = Mock()
        session.commit = Mock()
        session.refresh = Mock(side_effect=lambda u: setattr(u, 'id', 1))
        session.close = Mock()
        
        from src.backend.db import create_user
        
        user = create_user("newuser", "password123", "new@example.com")
        
        assert user.username == "newuser"
        session.commit.assert_called_once()


class TestUserAuthentication:
    """Test user authentication."""
    
    @patch("src.backend.db.get_session")
    def test_authenticate_user_success(self, mock_get_session):
        """Test successful authentication."""
        session = MagicMock()
        mock_get_session.return_value = session
        
        # Mock user query result
        mock_user = Mock()
        mock_user.password_hash = "5e884898da28047151d0e56f8dc6292773603d0d6aabbdd62a11ef721d1542d8"
        mock_user.last_login = None
        session.query.return_value.filter.return_value.first.return_value = mock_user
        session.commit = Mock()
        session.close = Mock()
        
        from src.backend.db import authenticate_user
        
        user = authenticate_user("testuser", "password")
        
        assert user is not None
    
    @patch("src.backend.db.get_session")
    def test_authenticate_user_failure(self, mock_get_session):
        """Test failed authentication."""
        session = MagicMock()
        mock_get_session.return_value = session
        
        # No user found
        session.query.return_value.filter.return_value.first.return_value = None
        session.close = Mock()
        
        from src.backend.db import authenticate_user
        
        user = authenticate_user("invalid", "wrongpassword")
        
        assert user is None


class TestUserQueries:
    """Test user query functions."""
    
    @patch("src.backend.db.get_session")
    def test_get_user_by_username(self, mock_get_session, mock_user):
        """Test getting user by username."""
        session = MagicMock()
        mock_get_session.return_value = session
        session.query.return_value.filter.return_value.first.return_value = mock_user
        session.close = Mock()
        
        from src.backend.db import get_user_by_username
        
        user = get_user_by_username("testuser")
        
        assert user is not None
        assert user.username == "testuser"
    
    @patch("src.backend.db.get_session")
    def test_get_user_by_id(self, mock_get_session, mock_user):
        """Test getting user by ID."""
        session = MagicMock()
        mock_get_session.return_value = session
        session.query.return_value.filter.return_value.first.return_value = mock_user
        session.close = Mock()
        
        from src.backend.db import get_user_by_id
        
        user = get_user_by_id(1)
        
        assert user is not None
        assert user.id == 1


class TestQueryLogging:
    """Test query logging functions."""
    
    @patch("src.backend.db.get_session")
    def test_log_query(self, mock_get_session):
        """Test logging a query."""
        session = MagicMock()
        mock_get_session.return_value = session
        session.add = Mock()
        session.commit = Mock()
        session.close = Mock()
        
        from src.backend.db import log_query
        
        log_query(
            user_id=1,
            query_text="What are the terms?",
            response_text="The terms are...",
            sources='[{"file": "test.pdf"}]',
            tokens_used=100
        )
        
        session.add.assert_called_once()
        session.commit.assert_called_once()


class TestPasswordReset:
    """Test password reset functions."""
    
    @patch("src.backend.db.get_session")
    def test_create_password_reset_token(self, mock_get_session):
        """Test creating password reset token."""
        session = MagicMock()
        mock_get_session.return_value = session
        session.add = Mock()
        session.commit = Mock()
        session.close = Mock()
        
        from src.backend.db import create_password_reset_token
        import secrets
        
        token = create_password_reset_token(1)
        
        assert isinstance(token, str)
        assert len(token) > 0
    
    @patch("src.backend.db.get_session")
    def test_reset_password(self, mock_get_session):
        """Test resetting password."""
        session = MagicMock()
        mock_get_session.return_value = session
        
        mock_user = Mock()
        mock_user.password_hash = "old_hash"
        session.query.return_value.filter.return_value.first.return_value = mock_user
        session.commit = Mock()
        session.close = Mock()
        
        from src.backend.db import reset_password
        
        reset_password(1, "newpassword123")
        
        assert mock_user.password_hash != "old_hash"
        session.commit.assert_called_once()


class TestDatabaseConnection:
    """Test database connection functions."""
    
    def test_get_database_url(self):
        """Test building database URL."""
        with patch("src.backend.db.POSTGRES_CONFIG", {
            "host": "localhost",
            "port": 5432,
            "database": "test_db",
            "user": "test_user",
            "password": "test_pass"
        }):
            from src.backend.db import get_database_url
            
            url = get_database_url()
            
            assert "postgresql://" in url
            assert "test_user" in url
            assert "test_db" in url
    
    @patch("src.backend.db.create_engine")
    def test_get_engine(self, mock_create_engine):
        """Test creating database engine."""
        from src.backend.db import get_engine
        
        engine = get_engine()
        
        mock_create_engine.assert_called_once()


# Run tests
if __name__ == "__main__":
    pytest.main([__file__, "-v"])