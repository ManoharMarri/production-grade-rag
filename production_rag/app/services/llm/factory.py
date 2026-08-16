"""LLM factory."""
from app.config import get_settings
from app.core.logging import get_logger
from app.services.llm.base import BaseLLM
from app.services.llm.openai_llm import OpenAILLM

logger = get_logger(__name__)
settings = get_settings()


class LLMFactory:
    """Factory for LLM providers."""

    _llms: dict[str, BaseLLM] = {}

    @classmethod
    def get_llm(cls, provider: str = "openai") -> BaseLLM:
        """Get or create LLM."""
        if provider not in cls._llms:
            if provider == "openai":
                cls._llms[provider] = OpenAILLM()
            else:
                raise ValueError(f"Unknown LLM provider: {provider}")

            logger.info(f"Initialized LLM: {provider}")

        return cls._llms[provider]

    @classmethod
    def get_default_llm(cls) -> BaseLLM:
        """Get default LLM."""
        return cls.get_llm("openai")
