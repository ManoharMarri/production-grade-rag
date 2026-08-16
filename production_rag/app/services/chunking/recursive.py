"""Recursive character text chunking."""
import asyncio
from typing import List

from app.models.document import ChunkMetadata, DocumentChunk
from app.services.chunking.base import BaseChunker


class RecursiveCharacterChunker(BaseChunker):
    """Recursive character chunker with hierarchical separators."""

    # Default separators in order of priority
    DEFAULT_SEPARATORS = ["\n\n", "\n", ". ", " ", ""]

    def __init__(self, separators: List[str] = None):
        self.separators = separators or self.DEFAULT_SEPARATORS

    def get_name(self) -> str:
        return "recursive_character"

    async def chunk_text(
        self,
        text: str,
        document_id: str,
        chunk_size: int = 512,
        chunk_overlap: int = 128,
        **kwargs
    ) -> List[DocumentChunk]:
        """Recursively split text by separators."""
        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(
            None, self._chunk_sync, text, document_id, chunk_size, chunk_overlap
        )

    def _chunk_sync(
        self,
        text: str,
        document_id: str,
        chunk_size: int,
        chunk_overlap: int
    ) -> List[DocumentChunk]:
        """Synchronous chunking logic."""
        chunks = []
        chunk_index = 0
        start_pos = 0

        while start_pos < len(text):
            # Find optimal split point
            end_pos = min(start_pos + chunk_size, len(text))

            if end_pos < len(text):
                # Try to find a natural break point
                best_split = self._find_split_point(text, start_pos, end_pos)
                if best_split > start_pos:
                    end_pos = best_split

            chunk_text = text[start_pos:end_pos].strip()
            if chunk_text:
                chunk = DocumentChunk(
                    document_id=document_id,
                    content=chunk_text,
                    metadata=ChunkMetadata(
                        chunk_index=chunk_index,
                        start_char=start_pos,
                        end_char=end_pos,
                        word_count=len(chunk_text.split())
                    )
                )
                chunks.append(chunk)
                chunk_index += 1

            # Move start position with overlap
            start_pos = end_pos - chunk_overlap if end_pos < len(text) else end_pos
            if start_pos >= end_pos:
                break

        return chunks

    def _find_split_point(self, text: str, start: int, end: int) -> int:
        """Find the best split point within range."""
        search_text = text[start:end]

        for separator in self.separators:
            if not separator:
                continue
            # Find last occurrence of separator
            idx = search_text.rfind(separator)
            if idx != -1:
                return start + idx + len(separator)

        return end
