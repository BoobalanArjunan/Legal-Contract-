"""
LLM integration module for connecting to external language models.
Supports Groq API and OpenAI API for generating responses.
"""

import os
import sys
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple

# Add project root to path
project_root = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(project_root))

from config.settings import LLM_CONFIG


class LLMClient:
    """Client for interacting with LLM APIs."""
    
    def __init__(self, provider: str = "groq", model: Optional[str] = None):
        """
        Initialize the LLM client.
        
        Args:
            provider: LLM provider ("groq" or "openai")
            model: Model name to use
        """
        self.provider = provider.lower()
        self.model = model or LLM_CONFIG.get("default_model")
        self.client = None
        self._initialize()
    
    def _initialize(self):
        """Initialize the LLM client."""
        if self.provider == "groq":
            self._init_groq()
        elif self.provider == "openai":
            self._init_openai()
        else:
            raise ValueError(f"Unknown provider: {self.provider}")
    
    def _init_groq(self):
        """Initialize Groq client."""
        try:
            from groq import Groq
            api_key = LLM_CONFIG.get("groq_api_key")
            if not api_key:
                print("Warning: GROQ_API_KEY not set")
                return
            self.client = Groq(api_key=api_key)
        except ImportError:
            print("Warning: groq package not installed")
            self.client = None
    
    def _init_openai(self):
        """Initialize OpenAI client."""
        try:
            from openai import OpenAI
            api_key = LLM_CONFIG.get("openai_api_key")
            if not api_key:
                print("Warning: OPENAI_API_KEY not set")
                return
            self.client = OpenAI(api_key=api_key)
        except ImportError:
            print("Warning: openai package not installed")
            self.client = None
    
    def generate_response(self, prompt: str, context: Optional[str] = None,
                          system_prompt: Optional[str] = None,
                          temperature: float = 0.7,
                          max_tokens: int = 4096) -> Tuple[str, int]:
        """
        Generate a response from the LLM.
        
        Args:
            prompt: User prompt
            context: Retrieved context from vector DB
            system_prompt: Optional system prompt
            temperature: Sampling temperature
            max_tokens: Maximum tokens to generate
            
        Returns:
            Tuple of (response_text, tokens_used)
        """
        if self.client is None:
            return "LLM client not initialized. Please configure API keys.", 0
        
        # Build the full prompt
        if context:
            full_prompt = f"""Context from documents:
{context}

User question: {prompt}

Please provide a detailed answer based on the context above. If the context doesn't contain relevant information, say so clearly."""
        else:
            full_prompt = prompt
        
        # Build messages
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": full_prompt})
        
        try:
            if self.provider == "groq":
                return self._generate_groq(messages, temperature, max_tokens)
            elif self.provider == "openai":
                return self._generate_openai(messages, temperature, max_tokens)
        except Exception as e:
            return f"Error generating response: {str(e)}", 0
    
    def _generate_groq(self, messages: List[Dict], temperature: float, 
                       max_tokens: int) -> Tuple[str, int]:
        """Generate response using Groq API."""
        response = self.client.chat.completions.create(
            model=self.model,
            messages=messages,
            temperature=temperature,
            max_tokens=max_tokens,
        )
        
        return response.choices[0].message.content, response.usage.total_tokens
    
    def _generate_openai(self, messages: List[Dict], temperature: float,
                          max_tokens: int) -> Tuple[str, int]:
        """Generate response using OpenAI API."""
        response = self.client.chat.completions.create(
            model=self.model,
            messages=messages,
            temperature=temperature,
            max_tokens=max_tokens,
        )
        
        return response.choices[0].message.content, response.usage.total_tokens
    
    def check_api_connection(self) -> Tuple[bool, str]:
        """
        Check if the API connection is valid.
        
        Returns:
            Tuple of (is_valid, message)
        """
        if self.client is None:
            return False, "Client not initialized"
        
        try:
            # Simple test prompt
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[{"role": "user", "content": "Hello"}],
                max_tokens=10,
            )
            return True, f"Connected successfully. Model: {self.model}"
        except Exception as e:
            return False, f"Connection failed: {str(e)}"


def create_llm_client(provider: str = "groq", model: Optional[str] = None) -> LLMClient:
    """
    Convenience function to create an LLM client.
    
    Args:
        provider: LLM provider
        model: Model name
        
    Returns:
        LLMClient instance
    """
    return LLMClient(provider, model)


def check_groq_api() -> Tuple[bool, str]:
    """
    Check Groq API connection.
    
    Returns:
        Tuple of (is_valid, message)
    """
    client = LLMClient("groq")
    return client.check_api_connection()


def check_openai_api() -> Tuple[bool, str]:
    """
    Check OpenAI API connection.
    
    Returns:
        Tuple of (is_valid, message)
    """
    client = LLMClient("openai")
    return client.check_api_connection()


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="LLM API utility")
    parser.add_argument("provider", choices=["groq", "openai"], help="LLM provider")
    parser.add_argument("--check", action="store_true", help="Check API connection")
    parser.add_argument("--prompt", help="Prompt to generate response")
    parser.add_argument("--context", help="Context for the prompt")
    
    args = parser.parse_args()
    
    client = LLMClient(args.provider)
    
    if args.check:
        is_valid, message = client.check_api_connection()
        print(message)
        sys.exit(0 if is_valid else 1)
    
    if args.prompt:
        response, tokens = client.generate_response(args.prompt, args.context)
        print(f"Response:\n{response}")
        print(f"\nTokens used: {tokens}")