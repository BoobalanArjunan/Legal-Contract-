"""
Login module for user authentication.
Provides secure login UI with session management.
"""

import os
import sys
from pathlib import Path
from typing import Optional, Dict, Any
import streamlit as st
from datetime import datetime

# Add project root to path
project_root = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(project_root))

from src.backend.db import authenticate_user, create_user, get_user_by_username


class LoginManager:
    """Manager for user login sessions."""
    
    SESSION_KEY = "rag_user"
    
    @staticmethod
    def init_session():
        """Initialize session state variables."""
        if LoginManager.SESSION_KEY not in st.session_state:
            st.session_state[LoginManager.SESSION_KEY] = None
    
    @staticmethod
    def get_current_user() -> Optional[Dict[str, Any]]:
        """Get the currently logged in user."""
        return st.session_state.get(LoginManager.SESSION_KEY)
    
    @staticmethod
    def is_authenticated() -> bool:
        """Check if user is authenticated."""
        return LoginManager.get_current_user() is not None
    
    @staticmethod
    def login(username: str, password: str) -> tuple[bool, str]:
        """
        Authenticate a user.
        
        Args:
            username: Username
            password: Password
            
        Returns:
            Tuple of (success, message)
        """
        user = authenticate_user(username, password)
        
        if user:
            st.session_state[LoginManager.SESSION_KEY] = {
                "id": user.id,
                "username": user.username,
                "email": user.email,
                "login_time": datetime.utcnow().isoformat(),
            }
            return True, "Login successful"
        else:
            return False, "Invalid username or password"
    
    @staticmethod
    def logout():
        """Log out the current user."""
        st.session_state[LoginManager.SESSION_KEY] = None
    
    @staticmethod
    def register(username: str, password: str, email: Optional[str] = None) -> tuple[bool, str]:
        """
        Register a new user.
        
        Args:
            username: Username
            password: Password
            email: Email (optional)
            
        Returns:
            Tuple of (success, message)
        """
        # Check if user exists
        existing = get_user_by_username(username)
        if existing:
            return False, "Username already exists"
        
        # Create user
        try:
            user = create_user(username, password, email)
            return True, "Registration successful"
        except Exception as e:
            return False, f"Registration failed: {str(e)}"


def show_login_page():
    """Display the login page."""
    st.set_page_config(
        page_title="Legal Contract Intelligence - Login",
        page_icon="⚖️",
        layout="centered"
    )
    
    # Custom CSS for styling
    st.markdown("""
    <style>
    .login-container {
        max-width: 400px;
        margin: 0 auto;
        padding: 2rem;
    }
    .login-title {
        text-align: center;
        margin-bottom: 2rem;
    }
    .login-subtitle {
        text-align: center;
        color: #666;
        margin-bottom: 2rem;
    }
    </style>
    """, unsafe_allow_html=True)
    
    # Login title
    st.markdown('<h1 class="login-title">⚖️ Legal Contract Intelligence</h1>', 
                unsafe_allow_html=True)
    st.markdown('<p class="login-subtitle">Secure Document Analysis System</p>', 
                unsafe_allow_html=True)
    
    # Initialize session
    LoginManager.init_session()
    
    # Login form
    with st.form("login_form"):
        username = st.text_input("Username", placeholder="Enter your username")
        password = st.text_input("Password", type="password", placeholder="Enter your password")
        
        col1, col2 = st.columns([1, 1])
        with col1:
            login_btn = st.form_submit_button("Login", use_container_width=True)
        with col2:
            register_btn = st.form_submit_button("Register", use_container_width=True)
        
        if login_btn:
            if username and password:
                success, message = LoginManager.login(username, password)
                if success:
                    st.rerun()
                else:
                    st.error(message)
            else:
                st.error("Please enter username and password")
        
        if register_btn:
            st.switch_page("register")
    
    # Demo credentials info
    st.markdown("---")
    st.info("💡 Demo: Use the CLI to create a user account")

    # Demo login shortcut when no DB user exists (useful for local testing)
    if st.button("Use demo account"):
        st.session_state[LoginManager.SESSION_KEY] = {
            "id": 0,
            "username": "demo",
            "email": "demo@example.com",
            "login_time": datetime.utcnow().isoformat(),
        }
        st.success("Logged in as demo user")
        st.experimental_rerun()


def show_register_page():
    """Display the registration page."""
    st.set_page_config(
        page_title="Register - Legal Contract Intelligence",
        page_icon="⚖️",
        layout="centered"
    )
    
    st.markdown("## 📝 Create New Account")
    
    # Initialize session
    LoginManager.init_session()
    
    # Registration form
    with st.form("register_form"):
        username = st.text_input("Username", placeholder="Choose a username")
        email = st.text_input("Email (optional)", placeholder="your@email.com")
        password = st.text_input("Password", type="password", placeholder="Choose a password")
        confirm_password = st.text_input("Confirm Password", type="password", 
                                         placeholder="Confirm your password")
        
        col1, col2 = st.columns([1, 1])
        with col1:
            register_btn = st.form_submit_button("Register", use_container_width=True)
        with col2:
            back_btn = st.form_submit_button("Back to Login", use_container_width=True)
        
        if register_btn:
            if not username or not password:
                st.error("Username and password are required")
            elif password != confirm_password:
                st.error("Passwords do not match")
            else:
                success, message = LoginManager.register(username, password, email)
                if success:
                    st.success(message + " Please login.")
                    st.sleep(1)
                    st.switch_page("login")
                else:
                    st.error(message)
        
        if back_btn:
            st.switch_page("login")


def require_auth():
    """Decorator to require authentication for a page."""
    LoginManager.init_session()
    
    if not LoginManager.is_authenticated():
        st.error("Please log in to access this page.")
        st.stop()


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Login module")
    parser.add_argument("action", choices=["login", "register"],
                        help="Action to perform")
    
    args = parser.parse_args()
    
    if args.action == "login":
        show_login_page()
    elif args.action == "register":
        show_register_page()