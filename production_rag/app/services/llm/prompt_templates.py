"""Production-grade prompt templates for RAG."""
from typing import List, Optional

from app.models.document import RetrievalResult


class PromptTemplates:
    """Collection of optimized RAG prompt templates."""

    SYSTEM_PROMPT = """You are a precise, helpful AI assistant that answers questions based on the provided context. Follow these rules strictly:

1. Answer ONLY using the provided context documents
2. If the context doesn't contain the answer, say "I don't have enough information to answer this question"
3. Cite your sources using [Source: document_id] format
4. Be concise but thorough
5. If multiple sources conflict, mention the discrepancy
6. Do not hallucinate or make up information
7. Maintain a professional, neutral tone"""

    RAG_TEMPLATE = """Context information is below.
---------------------
{context}
---------------------
Given the context information and no prior knowledge, answer the following question. If the answer is not in the context, say you don't know.

Question: {question}

Answer:"""

    RAG_WITH_CITATION_TEMPLATE = """You have access to the following documents:

{context}

Based strictly on these documents, answer the question. Cite specific sources using [Source: ID] notation.

Question: {question}

Provide a clear, accurate answer with citations:"""

    MULTI_QUERY_TEMPLATE = """Generate 3 different versions of the given user question to retrieve relevant documents from a vector database.
By generating multiple perspectives, we can overcome limitations of distance-based similarity search.

Original question: {question}

Generate alternative questions:"""

    @classmethod
    def format_context(cls, results: List[RetrievalResult]) -> str:
        """Format retrieval results into context string."""
        context_parts = []
        for i, result in enumerate(results, 1):
            source_ref = f"[Source: {result.document_id}]"
            context_parts.append(
                f"Document {i} {source_ref}:
{result.content}
"
            )
        return "\n---\n".join(context_parts)

    @classmethod
    def build_rag_prompt(
        cls,
        question: str,
        results: List[RetrievalResult],
        include_citations: bool = True
    ) -> str:
        """Build complete RAG prompt."""
        context = cls.format_context(results)

        if include_citations:
            return cls.RAG_WITH_CITATION_TEMPLATE.format(
                context=context,
                question=question
            )
        return cls.RAG_TEMPLATE.format(
            context=context,
            question=question
        )

    @classmethod
    def build_multi_query_prompt(cls, question: str) -> str:
        """Build multi-query generation prompt."""
        return cls.MULTI_QUERY_TEMPLATE.format(question=question)


class AdvancedPromptTemplates(PromptTemplates):
    """Advanced prompts with chain-of-thought and reasoning."""

    CHAIN_OF_THOUGHT_TEMPLATE = """You must answer the question using only the provided documents. Think step by step:

Step 1 - Identify relevant information in the documents
Step 2 - Synthesize the information
Step 3 - Formulate the answer with citations
Step 4 - Verify the answer is supported by the documents

Documents:
{context}

Question: {question}

Step-by-step answer:"""

    HALLUCINATION_GUARD_TEMPLATE = """You are a fact-checking assistant. Answer using ONLY the verified information below. If uncertain, state "I cannot verify this from the provided documents."

Verified Context:
{context}

Question: {question}

Verified Answer (with confidence level):"""
