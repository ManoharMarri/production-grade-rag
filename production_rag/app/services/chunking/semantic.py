"""Semantic chunking based on sentence embeddings."""
import asyncio
from typing import List

import numpy as np
from app.models.document import ChunkMetadata, DocumentChunk
from app.services.chunking.base import BaseChunker
from app.services.embedding.base import BaseEmbedder


class SemanticChunker(BaseChunker):
    """Semantic chunker that splits at semantic boundaries."""

    def __init__(self, embedder: BaseEmbedder, similarity_threshold: float = 0.8):
        self.embedder = embedder
        self.similarity_threshold = similarity_threshold

    def get_name(self) -> str:
        return "semantic"

    async def chunk_text(
        self,
        text: str,
        document_id: str,
        chunk_size: int = 512,
        chunk_overlap: int = 128,
        **kwargs
    ) -> List[DocumentChunk]:
        """Chunk text based on semantic similarity of sentences."""
        # Split into sentences
        sentences = self._split_sentences(text)
        if len(sentences) <= 1:
            return self._create_single_chunk(text, document_id)

        # Get embeddings for sentences
        embeddings = await self.embedder.embed_batch(sentences)

        # Group sentences into semantically coherent chunks
        chunks = []
        current_chunk = [sentences[0]]
        current_embedding = embeddings[0]
        chunk_index = 0
        start_char = 0

        for i in range(1, len(sentences)):
            similarity = self._cosine_similarity(current_embedding, embeddings[i])

            if similarity < self.similarity_threshold and len(" ".join(current_chunk)) > chunk_size * 0.5:
                # Semantic boundary found
                chunk_text = " ".join(current_chunk)
                end_char = start_char + len(chunk_text)

                chunks.append(DocumentChunk(
                    document_id=document_id,
                    content=chunk_text,
                    metadata=ChunkMetadata(
                        chunk_index=chunk_index,
                        start_char=start_char,
                        end_char=end_char,
                        word_count=len(chunk_text.split())
                    )
                ))

                chunk_index += 1
                start_char = end_char
                current_chunk = [sentences[i]]
                current_embedding = embeddings[i]
            else:
                current_chunk.append(sentences[i])
                # Update average embedding
                current_embedding = np.mean([current_embedding, embeddings[i]], axis=0)

        # Add remaining sentences
        if current_chunk:
            chunk_text = " ".join(current_chunk)
            end_char = start_char + len(chunk_text)
            chunks.append(DocumentChunk(
                document_id=document_id,
                content=chunk_text,
                metadata=ChunkMetadata(
                    chunk_index=chunk_index,
                    start_char=start_char,
                    end_char=end_char,
                    word_count=len(chunk_text.split())
                )
            ))

        return chunks

    def _split_sentences(self, text: str) -> List[str]:
        """Split text into sentences."""
        import re
        # Simple sentence splitting
        sentences = re.split(r'(?<=[.!?])\s+', text)
        return [s.strip() for s in sentences if s.strip()]

    def _cosine_similarity(self, a: np.ndarray, b: np.ndarray) -> float:
        """Calculate cosine similarity."""
        return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))

    def _create_single_chunk(self, text: str, document_id: str) -> List[DocumentChunk]:
        """Create a single chunk for short texts."""
        return [DocumentChunk(
            document_id=document_id,
            content=text,
            metadata=ChunkMetadata(
                chunk_index=0,
                start_char=0,
                end_char=len(text),
                word_count=len(text.split())
            )
        )]
