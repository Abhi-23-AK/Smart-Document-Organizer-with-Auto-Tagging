"""
file_utils.py — Text extraction from uploaded documents.

Supports:
  • PDF  → pdfplumber
  • DOCX → python-docx
  • Images (PNG, JPG, TIFF, BMP) → pytesseract OCR
"""
import os
import logging

logger = logging.getLogger(__name__)


def extract_text_from_pdf(file_path: str) -> str:
    """
    Extract text from a PDF file using pdfplumber.

    Args:
        file_path: Absolute path to the PDF file.

    Returns:
        Extracted text as a single string.
    """
    try:
        import pdfplumber
        text_parts = []
        with pdfplumber.open(file_path) as pdf:
            for page in pdf.pages:
                page_text = page.extract_text()
                if page_text:
                    text_parts.append(page_text)
        return '\n'.join(text_parts)
    except ImportError:
        logger.warning("pdfplumber not installed. PDF text extraction unavailable.")
        return ''
    except Exception as e:
        logger.error(f"Error extracting text from PDF: {e}")
        return ''


def extract_text_from_docx(file_path: str) -> str:
    """
    Extract text from a DOCX file using python-docx.
    """
    try:
        from docx import Document as DocxDocument
        doc = DocxDocument(file_path)
        text_parts = [para.text for para in doc.paragraphs if para.text.strip()]
        return '\n'.join(text_parts)
    except Exception as e:
        logger.error(f"Error extracting text from DOCX: {e}")
        return ''


def extract_text(file_path: str) -> str:
    """
    Dispatcher — detects file type by extension and routes to
    the appropriate extraction function.
    (Note: Images are handled natively by AI in the view)
    """
    ext = os.path.splitext(file_path)[1].lower()

    if ext == '.pdf':
        return extract_text_from_pdf(file_path)
    elif ext == '.docx':
        return extract_text_from_docx(file_path)
    else:
        # Images return empty; AI will handle them via Vision
        return ''
