"""Base retrieval interface."""
from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional

from app.models.document import RetrievalResult


class BaseRetriever(ABC):
    """Abstract base class for retrieval strategies."""

    @abstractmethod
    async def retrieve(
        self,
        query: str,
        top_k: int = 10,
        filters: Optional[Dict[str, Any]] = None
    ) -> List[RetrievalResult]:
        """Retrieve relevant chunks."""
        pass
