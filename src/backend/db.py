"""
PostgreSQL database module for user management and session handling.
Provides database connection, user authentication, and query logging.
"""

import os
import sys
from pathlib import Path

# Add project root to path
project_root = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(project_root))

from config.settings import POSTGRES_CONFIG
from sqlalchemy import create_engine, Column, Integer, String, DateTime, Text, Boolean
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.orm import sessionmaker, Session
from datetime import datetime
import hashlib
import secrets

Base = declarative_base()


class User(Base):
    """User model for authentication."""
    __tablename__ = "users"

    id = Column(Integer, primary_key=True, autoincrement=True)
    username = Column(String(100), unique=True, nullable=False, index=True)
    password_hash = Column(String(256), nullable=False)
    email = Column(String(255), unique=True, nullable=True)
    created_at = Column(DateTime, default=datetime.utcnow)
    last_login = Column(DateTime, nullable=True)
    is_active = Column(Boolean, default=True)
    is_admin = Column(Boolean, default=False)


class QueryLog(Base):
    """Query log model for tracking user queries."""
    __tablename__ = "query_logs"

    id = Column(Integer, primary_key=True, autoincrement=True)
    user_id = Column(Integer, nullable=False, index=True)
    query_text = Column(Text, nullable=False)
    response_text = Column(Text, nullable=True)
    sources = Column(Text, nullable=True)  # JSON string of source documents
    created_at = Column(DateTime, default=datetime.utcnow)
    tokens_used = Column(Integer, default=0)


class PasswordReset(Base):
    """Password reset token storage."""
    __tablename__ = "password_resets"

    id = Column(Integer, primary_key=True, autoincrement=True)
    user_id = Column(Integer, nullable=False, index=True)
    token = Column(String(256), unique=True, nullable=False)
    expires_at = Column(DateTime, nullable=False)
    used = Column(Boolean, default=False)
    created_at = Column(DateTime, default=datetime.utcnow)


def get_database_url() -> str:
    """Build PostgreSQL connection URL from config."""
    return (
        f"postgresql://{POSTGRES_CONFIG['user']}:{POSTGRES_CONFIG['password']}"
        f"@{POSTGRES_CONFIG['host']}:{POSTGRES_CONFIG['port']}/{POSTGRES_CONFIG['database']}"
    )


def get_engine(echo: bool = False):
    """Create SQLAlchemy engine."""
    database_url = get_database_url()
    return create_engine(database_url, echo=echo)


def get_session() -> Session:
    """Get a new database session."""
    engine = get_engine()
    SessionLocal = sessionmaker(bind=engine)
    return SessionLocal()


def init_database():
    """Initialize database tables."""
    engine = get_engine()
    Base.metadata.create_all(engine)
    print("Database tables created successfully.")


def hash_password(password: str) -> str:
    """Hash a password using SHA-256."""
    return hashlib.sha256(password.encode()).hexdigest()


def verify_password(password: str, password_hash: str) -> bool:
    """Verify a password against its hash."""
    return hash_password(password) == password_hash


def create_user(username: str, password: str, email: str = None, is_admin: bool = False) -> User:
    """Create a new user."""
    session = get_session()
    try:
        user = User(
            username=username,
            password_hash=hash_password(password),
            email=email,
            is_admin=is_admin,
        )
        session.add(user)
        session.commit()
        session.refresh(user)
        return user
    finally:
        session.close()


def authenticate_user(username: str, password: str) -> User | None:
    """Authenticate a user by username and password."""
    session = get_session()
    try:
        user = session.query(User).filter(User.username == username).first()
        if user and verify_password(password, user.password_hash):
            user.last_login = datetime.utcnow()
            session.commit()
            return user
        return None
    finally:
        session.close()


def get_user_by_username(username: str) -> User | None:
    """Get user by username."""
    session = get_session()
    try:
        return session.query(User).filter(User.username == username).first()
    finally:
        session.close()


def get_user_by_id(user_id: int) -> User | None:
    """Get user by ID."""
    session = get_session()
    try:
        return session.query(User).filter(User.id == user_id).first()
    finally:
        session.close()


def log_query(user_id: int, query_text: str, response_text: str = None, 
              sources: str = None, tokens_used: int = 0):
    """Log a user query."""
    session = get_session()
    try:
        log = QueryLog(
            user_id=user_id,
            query_text=query_text,
            response_text=response_text,
            sources=sources,
            tokens_used=tokens_used,
        )
        session.add(log)
        session.commit()
    finally:
        session.close()


def get_query_logs(user_id: int, limit: int = 50):
    """Get query logs for a user."""
    session = get_session()
    try:
        return session.query(QueryLog).filter(
            QueryLog.user_id == user_id
        ).order_by(QueryLog.created_at.desc()).limit(limit).all()
    finally:
        session.close()


def create_password_reset_token(user_id: int) -> str:
    """Create a password reset token."""
    session = get_session()
    try:
        token = secrets.token_urlsafe(32)
        from datetime import timedelta
        reset = PasswordReset(
            user_id=user_id,
            token=token,
            expires_at=datetime.utcnow() + timedelta(hours=24)
        )
        session.add(reset)
        session.commit()
        return token
    finally:
        session.close()


def verify_password_reset_token(token: str) -> User | None:
    """Verify a password reset token and return the user."""
    session = get_session()
    try:
        reset = session.query(PasswordReset).filter(
            PasswordReset.token == token,
            PasswordReset.used == False,
            PasswordReset.expires_at > datetime.utcnow()
        ).first()
        
        if reset:
            return get_user_by_id(reset.user_id)
        return None
    finally:
        session.close()


def reset_password(user_id: int, new_password: str):
    """Reset a user's password."""
    session = get_session()
    try:
        user = session.query(User).filter(User.id == user_id).first()
        if user:
            user.password_hash = hash_password(new_password)
            session.commit()
    finally:
        session.close()


def mark_reset_token_used(token: str):
    """Mark a password reset token as used."""
    session = get_session()
    try:
        reset = session.query(PasswordReset).filter(
            PasswordReset.token == token
        ).first()
        if reset:
            reset.used = True
            session.commit()
    finally:
        session.close()


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Database management")
    parser.add_argument("command", choices=["init", "create-user", "reset-password"],
                        help="Command to run")
    parser.add_argument("--username", help="Username for create-user")
    parser.add_argument("--password", help="Password for create-user")
    parser.add_argument("--email", help="Email for create-user")
    parser.add_argument("--admin", action="store_true", help="Make user admin")
    parser.add_argument("--user-id", type=int, help="User ID for reset-password")
    
    args = parser.parse_args()
    
    if args.command == "init":
        init_database()
    elif args.command == "create-user":
        if not args.username or not args.password:
            print("Error: --username and --password required")
            sys.exit(1)
        user = create_user(args.username, args.password, args.email, args.admin)
        print(f"User created: {user.username} (ID: {user.id})")
    elif args.command == "reset-password":
        if not args.user_id or not args.password:
            print("Error: --user-id and --password required")
            sys.exit(1)
        reset_password(args.user_id, args.password)
        print(f"Password reset for user ID: {args.user_id}")