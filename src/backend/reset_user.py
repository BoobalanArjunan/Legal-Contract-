"""
Password reset functionality for user account recovery.
Provides secure token-based password reset flow.
"""

import os
import sys
from pathlib import Path

# Add project root to path
project_root = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(project_root))

from src.backend.db import (
    get_user_by_username,
    get_user_by_email,
    create_password_reset_token,
    verify_password_reset_token,
    reset_password,
    mark_reset_token_used,
    get_user_by_id,
)


def request_password_reset(username: str or None, email: str or None) -> str | None:
    """
    Request a password reset for a user.
    
    Args:
        username: The username of the account to reset
        email: The email associated with the account
        
    Returns:
        The reset token if successful, None otherwise
    """
    user = None
    
    if username:
        user = get_user_by_username(username)
    elif email:
        user = get_user_by_email(email)
    
    if user:
        return create_password_reset_token(user.id)
    return None


def confirm_password_reset(token: str, new_password: str) -> bool:
    """
    Confirm a password reset with a valid token.
    
    Args:
        token: The password reset token
        new_password: The new password to set
        
    Returns:
        True if successful, False otherwise
    """
    user = verify_password_reset_token(token)
    
    if user:
        reset_password(user.id, new_password)
        mark_reset_token_used(token)
        return True
    return False


def validate_password_strength(password: str) -> tuple[bool, str]:
    """
    Validate password strength.
    
    Args:
        password: The password to validate
        
    Returns:
        Tuple of (is_valid, error_message)
    """
    if len(password) < 8:
        return False, "Password must be at least 8 characters"
    
    if not any(c.isupper() for c in password):
        return False, "Password must contain at least one uppercase letter"
    
    if not any(c.islower() for c in password):
        return False, "Password must contain at least one lowercase letter"
    
    if not any(c.isdigit() for c in password):
        return False, "Password must contain at least one number"
    
    return True, ""


# Standalone functions that need to be added to db.py
def get_user_by_email(email: str):
    """Get user by email address."""
    from src.backend.db import get_session, User
    session = get_session()
    try:
        return session.query(User).filter(User.email == email).first()
    finally:
        session.close()


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Password reset utility")
    parser.add_argument("action", choices=["request", "confirm"],
                        help="Action to perform")
    parser.add_argument("--username", help="Username for password reset request")
    parser.add_argument("--email", help="Email for password reset request")
    parser.add_argument("--token", help="Token for password reset confirmation")
    parser.add_argument("--new-password", help="New password for confirmation")
    
    args = parser.parse_args()
    
    if args.action == "request":
        if not args.username and not args.email:
            print("Error: --username or --email required")
            sys.exit(1)
        
        token = request_password_reset(args.username, args.email)
        if token:
            print(f"Password reset token: {token}")
            print("This token will expire in 24 hours.")
        else:
            print("No account found with that username or email.")
    
    elif args.action == "confirm":
        if not args.token or not args.new_password:
            print("Error: --token and --new-password required")
            sys.exit(1)
        
        is_valid, error = validate_password_strength(args.new_password)
        if not is_valid:
            print(f"Error: {error}")
            sys.exit(1)
        
        if confirm_password_reset(args.token, args.new_password):
            print("Password successfully reset.")
        else:
            print("Invalid or expired token.")