"""Async document processing service."""
import asyncio
import io
import tempfile
from pathlib import Path
from typing import AsyncGenerator, BinaryIO, Dict, List, Optional, Tuple
from uuid import UUID

import aiofiles
from app.config import get_settings
from app.core.exceptions import DocumentProcessingError
from app.core.logging import get_logger
from app.models.document import Document, DocumentStatus, DocumentType

logger = get_logger(__name__)
settings = get_settings()


class DocumentProcessor:
    """Async document processor supporting multiple formats."""

    def __init__(self):
        self._processors = {
            DocumentType.PDF: self._process_pdf,
            DocumentType.TXT: self._process_text,
            DocumentType.MD: self._process_text,
            DocumentType.DOCX: self._process_docx,
            DocumentType.HTML: self._process_html,
        }

    async def process_document(
        self,
        file_content: bytes,
        filename: str,
        mime_type: str,
        owner_id: UUID
    ) -> Document:
        """Process a document asynchronously."""
        doc_type = self._detect_type(filename, mime_type)

        document = Document(
            filename=filename,
            original_name=filename,
            mime_type=mime_type,
            size_bytes=len(file_content),
            status=DocumentStatus.PROCESSING,
            owner_id=owner_id,
            metadata={"document_type": doc_type.value}
        )

        try:
            processor = self._processors.get(doc_type)
            if not processor:
                raise DocumentProcessingError(f"Unsupported document type: {doc_type}")

            text, meta = await processor(file_content)
            document.metadata.update(meta)
            document.metadata["extracted_text_length"] = len(text)
            document.status = DocumentStatus.CHUNKING

            logger.info(
                "Document processed",
                document_id=str(document.id),
                type=doc_type.value,
                text_length=len(text)
            )

            return document, text

        except Exception as e:
            document.status = DocumentStatus.FAILED
            document.error_message = str(e)
            logger.error(
                "Document processing failed",
                document_id=str(document.id),
                error=str(e)
            )
            raise DocumentProcessingError(f"Failed to process document: {e}")

    def _detect_type(self, filename: str, mime_type: str) -> DocumentType:
        """Detect document type from filename and mime type."""
        ext = Path(filename).suffix.lower()
        type_map = {
            ".pdf": DocumentType.PDF,
            ".txt": DocumentType.TXT,
            ".md": DocumentType.MD,
            ".docx": DocumentType.DOCX,
            ".html": DocumentType.HTML,
            ".htm": DocumentType.HTML,
        }

        mime_map = {
            "application/pdf": DocumentType.PDF,
            "text/plain": DocumentType.TXT,
            "text/markdown": DocumentType.MD,
            "application/vnd.openxmlformats-officedocument.wordprocessingml.document": DocumentType.DOCX,
            "text/html": DocumentType.HTML,
        }

        return type_map.get(ext) or mime_map.get(mime_type, DocumentType.TXT)

    async def _process_pdf(self, content: bytes) -> Tuple[str, Dict]:
        """Process PDF document asynchronously."""
        try:
            import pypdf
            from pypdf import PdfReader
        except ImportError:
            raise DocumentProcessingError("pypdf not installed")

        # Run CPU-intensive PDF parsing in thread pool
        loop = asyncio.get_event_loop()

        def _parse_pdf():
            reader = PdfReader(io.BytesIO(content))
            texts = []
            metadata = {
                "total_pages": len(reader.pages),
                "pages": []
            }

            for i, page in enumerate(reader.pages):
                page_text = page.extract_text() or ""
                texts.append(page_text)
                metadata["pages"].append({
                    "page_number": i + 1,
                    "char_count": len(page_text)
                })

            return "\n".join(texts), metadata

        return await loop.run_in_executor(None, _parse_pdf)

    async def _process_text(self, content: bytes) -> Tuple[str, Dict]:
        """Process text/markdown documents."""
        text = content.decode("utf-8", errors="replace")
        return text, {"encoding": "utf-8", "line_count": text.count("\n")}

    async def _process_docx(self, content: bytes) -> Tuple[str, Dict]:
        """Process DOCX document asynchronously."""
        try:
            import docx
        except ImportError:
            raise DocumentProcessingError("python-docx not installed")

        loop = asyncio.get_event_loop()

        def _parse_docx():
            doc = docx.Document(io.BytesIO(content))
            paragraphs = [p.text for p in doc.paragraphs if p.text.strip()]

            metadata = {
                "paragraph_count": len(doc.paragraphs),
                "non_empty_paragraphs": len(paragraphs)
            }

            return "\n".join(paragraphs), metadata

        return await loop.run_in_executor(None, _parse_docx)

    async def _process_html(self, content: bytes) -> Tuple[str, Dict]:
        """Process HTML document asynchronously."""
        try:
            from bs4 import BeautifulSoup
        except ImportError:
            raise DocumentProcessingError("beautifulsoup4 not installed")

        loop = asyncio.get_event_loop()

        def _parse_html():
            soup = BeautifulSoup(content, "html.parser")
            # Remove script and style elements
            for script in soup(["script", "style"]):
                script.decompose()
            text = soup.get_text(separator="\n", strip=True)
            return text, {"title": soup.title.string if soup.title else None}

        return await loop.run_in_executor(None, _parse_html)

    async def extract_metadata(self, content: bytes, doc_type: DocumentType) -> Dict:
        """Extract metadata from document without full text extraction."""
        metadata = {"size_bytes": len(content)}

        if doc_type == DocumentType.PDF:
            try:
                from pypdf import PdfReader
                reader = PdfReader(io.BytesIO(content))
                metadata["total_pages"] = len(reader.pages)
                if reader.metadata:
                    metadata["pdf_title"] = reader.metadata.title
                    metadata["pdf_author"] = reader.metadata.author
            except Exception:
                pass

        return metadata


# Singleton instance
document_processor = DocumentProcessor()
