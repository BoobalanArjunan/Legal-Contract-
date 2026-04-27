"""
PDF processing tests for the RAG system.
Tests PDF parsing, text extraction, and chunking functions.
"""

import os
import sys
from pathlib import Path
import pytest
from unittest.mock import Mock, patch, MagicMock, mock_open
from io import BytesIO

# Add project root to path
project_root = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(project_root))


# Test fixtures
@pytest.fixture
def sample_pdf_text():
    """Sample PDF text for testing."""
    return """
    CONTRACT AGREEMENT
    
    This Agreement is entered into as of January 1, 2024.
    
    PARTIES:
    - Party A: ABC Corporation
    - Party B: XYZ Inc.
    
    TERMS:
    1. Payment Terms: Net 30 days
    2. Term: 12 months
    3. Confidentiality: 5 years
    
    SIGNATURES:
    _________________    _________________
    Party A            Party B
    """


@pytest.fixture
def sample_chunks():
    """Sample text chunks for testing."""
    return [
        {
            "text": "CONTRACT AGREEMENT This Agreement is entered into as of January 1, 2024.",
            "char_count": 80,
            "chunk_id": 0,
            "source": "contract"
        },
        {
            "text": "PARTIES: Party A: ABC Corporation Party B: XYZ Inc.",
            "char_count": 60,
            "chunk_id": 1,
            "source": "contract"
        }
    ]


# Test cases
class TestContractParser:
    """Test contract parser class."""
    
    def test_init(self):
        """Test parser initialization."""
        from src.data_processing.contract_parser import ContractParser
        
        parser = ContractParser(chunk_size=500, chunk_overlap=100)
        
        assert parser.chunk_size == 500
        assert parser.chunk_overlap == 100
    
    def test_init_default(self):
        """Test parser with default parameters."""
        from src.data_processing.contract_parser import ContractParser
        
        parser = ContractParser()
        
        assert parser.chunk_size == 1000
        assert parser.chunk_overlap == 200


class TestTextCleaning:
    """Test text cleaning functions."""
    
    def test_clean_text_whitespace(self):
        """Test cleaning excessive whitespace."""
        from src.data_processing.contract_parser import ContractParser
        
        parser = ContractParser()
        text = "This  is   a    test"
        
        cleaned = parser.clean_text(text)
        
        assert "   " not in cleaned
        assert "This is a test" == cleaned
    
    def test_clean_text_page_numbers(self):
        """Test removing page numbers."""
        from src.data_processing.contract_parser import ContractParser
        
        parser = ContractParser()
        text = "Some text\n\n   1   \n\nMore text"
        
        cleaned = parser.clean_text(text)
        
        assert "\n1\n" not in cleaned
    
    def test_clean_text_boilerplate(self):
        """Test removing boilerplate text."""
        from src.data_processing.contract_parser import ContractParser
        
        parser = ContractParser()
        text = "Confidential Contract Copyright 2024"
        
        cleaned = parser.clean_text(text)
        
        assert "Confidential" not in cleaned
        assert "Copyright" not in cleaned


class TestTextChunking:
    """Test text chunking functions."""
    
    def test_chunk_text_basic(self):
        """Test basic text chunking."""
        from src.data_processing.contract_parser import ContractParser
        
        parser = ContractParser(chunk_size=100, chunk_overlap=20)
        text = "This is a test paragraph. " * 10
        
        chunks = parser.chunk_text(text)
        
        assert len(chunks) > 0
        assert all("text" in chunk for chunk in chunks)
        assert all("char_count" in chunk for chunk in chunks)
    
    def test_chunk_text_empty(self):
        """Test chunking empty text."""
        from src.data_processing.contract_parser import ContractParser
        
        parser = ContractParser()
        chunks = parser.chunk_text("")
        
        assert len(chunks) == 0
    
    def test_chunk_text_small(self):
        """Test chunking small text."""
        from src.data_processing.contract_parser import ContractParser
        
        parser = ContractParser(chunk_size=1000, chunk_overlap=200)
        text = "Short text."
        
        chunks = parser.chunk_text(text)
        
        assert len(chunks) == 1
        assert chunks[0]["text"] == "Short text."


class TestPDFExtraction:
    """Test PDF extraction functions."""
    
    @patch("src.data_processing.contract_parser.pdfplumber")
    def test_extract_text_from_pdf_plumber(self, mock_plumber):
        """Test extracting text using pdfplumber."""
        # Mock PDF
        mock_page = Mock()
        mock_page.extract_text.return_value = "Sample text"
        mock_pdf = Mock()
        mock_pdf.pages = [mock_page]
        mock_plumber.open.return_value.__enter__.return_value = mock_pdf
        
        from src.data_processing.contract_parser import ContractParser
        
        parser = ContractParser()
        text = parser.extract_text_from_pdf("/tmp/test.pdf")
        
        assert "Sample text" in text
        mock_plumber.open.assert_called_once()
    
    @patch("src.data_processing.contract_parser.pdfplumber", None)
    @patch("src.data_processing.contract_parser.PdfReader")
    def test_extract_text_from_pdf_pypdf(self, mock_reader):
        """Test extracting text using pypdf as fallback."""
        # Mock PDF
        mock_page = Mock()
        mock_page.extract_text.return_value = "Sample text"
        mock_pdf = Mock()
        mock_pdf.pages = [mock_page]
        mock_reader.return_value = mock_pdf
        
        from src.data_processing.contract_parser import ContractParser
        
        parser = ContractParser()
        text = parser.extract_text_from_pdf("/tmp/test.pdf")
        
        assert "Sample text" in text


class TestFileExtraction:
    """Test file extraction by type."""
    
    def test_extract_text_from_txt(self, tmp_path):
        """Test extracting from TXT file."""
        from src.data_processing.contract_parser import ContractParser
        
        # Create temp TXT file
        test_file = tmp_path / "test.txt"
        test_file.write_text("Test content")
        
        parser = ContractParser()
        text = parser.extract_text_from_file(str(test_file))
        
        assert text == "Test content"
    
    def test_extract_text_from_md(self, tmp_path):
        """Test extracting from MD file."""
        from src.data_processing.contract_parser import ContractParser
        
        # Create temp MD file
        test_file = tmp_path / "test.md"
        test_file.write_text("# Markdown content")
        
        parser = ContractParser()
        text = parser.extract_text_from_file(str(test_file))
        
        assert "# Markdown content" in text
    
    def test_extract_text_unsupported(self):
        """Test extracting from unsupported file type."""
        from src.data_processing.contract_parser import ContractParser
        
        parser = ContractParser()
        
        with pytest.raises(ValueError) as exc_info:
            parser.extract_text_from_file("/tmp/test.docx")
        
        assert "Unsupported" in str(exc_info.value)


class TestContractParsing:
    """Test full contract parsing pipeline."""
    
    @patch("src.data_processing.contract_parser.ContractParser.extract_text_from_file")
    @patch("src.data_processing.contract_parser.ContractParser.clean_text")
    @patch("src.data_processing.contract_parser.ContractParser.chunk_text")
    def test_parse_contract(self, mock_chunk, mock_clean, mock_extract):
        """Test full contract parsing."""
        # Setup mocks
        mock_extract.return_value = "Raw text"
        mock_clean.return_value = "Cleaned text"
        mock_chunk.return_value = [{"text": "Chunk 1", "char_count": 50}]
        
        from src.data_processing.contract_parser import ContractParser
        
        parser = ContractParser()
        chunks = parser.parse_contract("/tmp/test.pdf")
        
        assert len(chunks) > 0
        mock_extract.assert_called_once()
        mock_clean.assert_called_once()
        mock_chunk.assert_called_once()
    
    def test_parse_contract_adds_metadata(self, tmp_path):
        """Test that parse_contract adds source file metadata."""
        from src.data_processing.contract_parser import ContractParser
        
        # Create temp file
        test_file = tmp_path / "contract.pdf"
        test_file.write_text("Test")
        
        # Mock the extraction
        with patch.object(ContractParser, 'extract_text_from_file', return_value="Test"):
            with patch.object(ContractParser, 'clean_text', return_value="Test"):
                with patch.object(ContractParser, 'chunk_text', return_value=[{"text": "Test", "char_count": 4}]):
                    parser = ContractParser()
                    chunks = parser.parse_contract(str(test_file))
        
        # Check metadata
        assert all("source_file" in chunk for chunk in chunks)


class TestChunkMetadata:
    """Test chunk metadata generation."""
    
    def test_chunk_has_id(self):
        """Test that chunks have IDs."""
        from src.data_processing.contract_parser import ContractParser
        
        parser = ContractParser(chunk_size=50, chunk_overlap=10)
        text = "Word " * 20
        
        chunks = parser.chunk_text(text)
        
        assert all("chunk_id" in chunk for chunk in chunks)
    
    def test_chunk_has_source(self):
        """Test that chunks have source type."""
        from src.data_processing.contract_parser import ContractParser
        
        parser = ContractParser()
        text = "Test text"
        
        chunks = parser.chunk_text(text)
        
        assert all(chunk.get("source") == "contract" for chunk in chunks)


class TestForceSplit:
    """Test force split functionality."""
    
    def test_force_split_long_chunks(self):
        """Test splitting very long chunks."""
        from src.data_processing.contract_parser import ContractParser
        
        parser = ContractParser(chunk_size=100, chunk_overlap=10)
        # Create text that will result in chunks > 1.5x chunk_size
        text = " ".join(["word"] * 500)
        
        chunks = parser.chunk_text(text)
        
        # Should have multiple chunks
        assert len(chunks) > 1


# Run tests
if __name__ == "__main__":
    pytest.main([__file__, "-v"])