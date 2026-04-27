"""
Contract parser for extracting and processing text from legal documents.
Supports PDF parsing, text extraction, and chunking for vector storage.
"""

import os
import sys
from pathlib import Path
from typing import List, Dict, Any, Optional
import re

# Add project root to path
project_root = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(project_root))

try:
    import pdfplumber
except ImportError:
    pdfplumber = None

try:
    from pypdf import PdfReader
except ImportError:
    PdfReader = None


class ContractParser:
    """Parser for legal contract documents."""
    
    def __init__(self, chunk_size: int = 1000, chunk_overlap: int = 200):
        """
        Initialize the contract parser.
        
        Args:
            chunk_size: Maximum size of each text chunk
            chunk_overlap: Overlap between consecutive chunks
        """
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
    
    def extract_text_from_pdf(self, file_path: str) -> str:
        """
        Extract text from a PDF file.
        
        Args:
            file_path: Path to the PDF file
            
        Returns:
            Extracted text as string
        """
        text = ""
        
        # Try pdfplumber first (better for complex layouts)
        if pdfplumber:
            try:
                with pdfplumber.open(file_path) as pdf:
                    for page in pdf.pages:
                        page_text = page.extract_text()
                        if page_text:
                            text += page_text + "\n"
                return text
            except Exception as e:
                print(f"pdfplumber error: {e}")
        
        # Fallback to pypdf
        if PdfReader:
            try:
                reader = PdfReader(file_path)
                for page in reader.pages:
                    text += page.extract_text() + "\n"
                return text
            except Exception as e:
                print(f"pypdf error: {e}")
        
        raise ValueError("No PDF parsing library available")
    
    def extract_text_from_file(self, file_path: str) -> str:
        """
        Extract text from any supported file.
        
        Args:
            file_path: Path to the file
            
        Returns:
            Extracted text as string
        """
        file_path = Path(file_path)
        extension = file_path.suffix.lower()
        
        if extension == ".pdf":
            return self.extract_text_from_pdf(str(file_path))
        elif extension in [".txt", ".md"]:
            return file_path.read_text(encoding="utf-8")
        else:
            raise ValueError(f"Unsupported file type: {extension}")
    
    def clean_text(self, text: str) -> str:
        """
        Clean and normalize extracted text.
        
        Args:
            text: Raw text to clean
            
        Returns:
            Cleaned text
        """
        # Remove excessive whitespace
        text = re.sub(r'\s+', ' ', text)
        
        # Remove page numbers (common patterns)
        text = re.sub(r'\n\s*\d+\s*\n', '\n', text)
        
        # Fix common OCR errors
        text = text.replace('|', 'I')
        text = text.replace('0', 'O')  # Context-dependent
        
        # Remove legal boilerplate (common headers/footers)
        boilerplate_patterns = [
            r'Page \d+ of \d+',
            r'Confidential',
            r'Copyright \d+',
        ]
        for pattern in boilerplate_patterns:
            text = re.sub(pattern, '', text, flags=re.IGNORECASE)
        
        return text.strip()
    
    def chunk_text(self, text: str) -> List[Dict[str, Any]]:
        """
        Split text into overlapping chunks.
        
        Args:
            text: Text to chunk
            
        Returns:
            List of chunk dictionaries with metadata
        """
        # Try to split by paragraphs first
        paragraphs = text.split('\n\n')
        
        chunks = []
        current_chunk = ""
        
        for para in paragraphs:
            para = para.strip()
            if not para:
                continue
            
            # If adding this paragraph would exceed chunk size, save current
            if len(current_chunk) + len(para) > self.chunk_size:
                if current_chunk:
                    chunks.append({
                        "text": current_chunk.strip(),
                        "char_count": len(current_chunk),
                    })
                
                # Start new chunk with overlap
                if self.chunk_overlap > 0 and chunks:
                    overlap_text = chunks[-1]["text"]
                    # Take last N characters as overlap
                    current_chunk = overlap_text[-self.chunk_overlap:] + " " + para
                else:
                    current_chunk = para
            else:
                current_chunk += " " + para if current_chunk else para
        
        # Add remaining chunk
        if current_chunk.strip():
            chunks.append({
                "text": current_chunk.strip(),
                "char_count": len(current_chunk),
            })
        
        # If chunks are too large, force split them
        final_chunks = []
        for chunk in chunks:
            if chunk["char_count"] > self.chunk_size * 1.5:
                # Force split
                sub_chunks = self._force_split(chunk["text"])
                final_chunks.extend(sub_chunks)
            else:
                final_chunks.append(chunk)
        
        # Add chunk metadata
        for i, chunk in enumerate(final_chunks):
            chunk["chunk_id"] = i
            chunk["source"] = "contract"
        
        return final_chunks
    
    def _force_split(self, text: str) -> List[Dict[str, Any]]:
        """
        Force split text into chunks when paragraph splitting fails.
        
        Args:
            text: Text to split
            
        Returns:
            List of chunk dictionaries
        """
        words = text.split()
        chunks = []
        current_chunk = []
        current_length = 0
        
        for word in words:
            word_length = len(word) + 1  # +1 for space
            
            if current_length + word_length > self.chunk_size:
                if current_chunk:
                    chunks.append({
                        "text": " ".join(current_chunk),
                        "char_count": sum(len(w) for w in current_chunk),
                    })
                    
                    # Apply overlap
                    overlap_words = current_chunk[-self.chunk_overlap//8:]
                    current_chunk = overlap_words + [word]
                    current_length = sum(len(w) + 1 for w in current_chunk)
                else:
                    # Single word too long, just add it
                    current_chunk = [word]
                    current_length = word_length
            else:
                current_chunk.append(word)
                current_length += word_length
        
        if current_chunk:
            chunks.append({
                "text": " ".join(current_chunk),
                "char_count": sum(len(w) for w in current_chunk),
            })
        
        return chunks
    
    def parse_contract(self, file_path: str) -> List[Dict[str, Any]]:
        """
        Full pipeline: extract, clean, and chunk a contract.
        
        Args:
            file_path: Path to the contract file
            
        Returns:
            List of processed text chunks
        """
        # Extract text
        raw_text = self.extract_text_from_file(file_path)
        
        # Clean text
        cleaned_text = self.clean_text(raw_text)
        
        # Chunk text
        chunks = self.chunk_text(cleaned_text)
        
        # Add source file metadata
        file_name = Path(file_path).name
        for chunk in chunks:
            chunk["source_file"] = file_name
        
        return chunks


def parse_contract_file(file_path: str, chunk_size: int = 1000, 
                       chunk_overlap: int = 200) -> List[Dict[str, Any]]:
    """
    Convenience function to parse a contract file.
    
    Args:
        file_path: Path to the contract file
        chunk_size: Maximum chunk size
        chunk_overlap: Overlap between chunks
        
    Returns:
        List of processed text chunks
    """
    parser = ContractParser(chunk_size, chunk_overlap)
    return parser.parse_contract(file_path)


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Contract parser")
    parser.add_argument("file", help="Path to contract file")
    parser.add_argument("--chunk-size", type=int, default=1000, help="Chunk size")
    parser.add_argument("--chunk-overlap", type=int, default=200, help="Chunk overlap")
    parser.add_argument("--output", help="Output file for chunks (JSON)")
    
    args = parser.parse_args()
    
    import json
    
    chunks = parse_contract_file(args.file, args.chunk_size, args.chunk_overlap)
    print(f"Extracted {len(chunks)} chunks from {args.file}")
    
    if args.output:
        with open(args.output, 'w') as f:
            json.dump(chunks, f, indent=2)
        print(f"Chunks saved to {args.output}")
    else:
        for i, chunk in enumerate(chunks[:3]):
            print(f"\n--- Chunk {i} ---")
            print(chunk["text"][:200] + "...")