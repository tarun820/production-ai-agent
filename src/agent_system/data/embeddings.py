"""384-dimensional embedding providers (LiteLLM + deterministic offline semantic embedder)."""

import hashlib
import math
import re
from typing import Protocol

import litellm

from agent_system.config import Settings

_TOKEN_RE = re.compile(r"[a-z0-9_]+")


class Embedder(Protocol):
    """Protocol for text embedding providers."""

    dim: int

    async def embed_texts(self, texts: list[str]) -> list[list[float]]:
        """Embed a batch of texts into fixed-size float vectors."""
        ...

    async def embed_query(self, text: str) -> list[float]:
        """Embed a single query string."""
        ...


class LocalSemanticEmbedder:
    """Zero-dependency 384-d L2-normalized feature-hashed semantic embedder.

    Combines weighted word unigrams, word bigrams, and character 3-5-grams
    so cosine similarity works reliably offline and in CI without API keys.
    """

    def __init__(self, dim: int = 384) -> None:
        self.dim = dim

    def _hash_feature(self, feature: str) -> tuple[int, float]:
        digest = hashlib.blake2b(feature.encode("utf-8"), digest_size=8).digest()
        raw = int.from_bytes(digest, "little")
        idx = raw % self.dim
        sign = 1.0 if ((raw >> 17) & 1) == 0 else -1.0
        return idx, sign

    def embed_sync(self, text: str) -> list[float]:
        vec = [0.0] * self.dim
        tokens = _TOKEN_RE.findall(text.lower())
        if not tokens:
            vec[0] = 1.0
            return vec

        # Word unigrams (strongest weight)
        for tok in tokens:
            idx, sign = self._hash_feature(f"w:{tok}")
            vec[idx] += sign * 2.0
            # Subword char n-grams for morphological/stem overlap
            if len(tok) >= 4:
                for i in range(len(tok) - 2):
                    idx_c, sign_c = self._hash_feature(f"c:{tok[i : i + 3]}")
                    vec[idx_c] += sign_c * 0.45

        # Word bigrams for phrase structure
        for i in range(len(tokens) - 1):
            idx_b, sign_b = self._hash_feature(f"b:{tokens[i]}_{tokens[i + 1]}")
            vec[idx_b] += sign_b * 1.25

        norm = math.sqrt(sum(v * v for v in vec))
        if norm == 0.0:
            vec[0] = 1.0
            return vec
        return [v / norm for v in vec]

    async def embed_texts(self, texts: list[str]) -> list[list[float]]:
        return [self.embed_sync(t) for t in texts]

    async def embed_query(self, text: str) -> list[float]:
        return self.embed_sync(text)


class LiteLLMEmbedder:
    """Remote embedding via LiteLLM with automatic fallback to local semantic embedder."""

    def __init__(
        self,
        model: str = "text-embedding-3-small",
        dim: int = 384,
        api_key: str | None = None,
    ) -> None:
        self.model = model
        self.dim = dim
        self.api_key = api_key
        self._fallback = LocalSemanticEmbedder(dim=dim)

    async def embed_texts(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        try:
            response = await litellm.aembedding(
                model=self.model,
                input=texts,
                dimensions=self.dim,
                api_key=self.api_key,
            )
            return [list(item["embedding"]) for item in response.data]
        except Exception:
            return await self._fallback.embed_texts(texts)

    async def embed_query(self, text: str) -> list[float]:
        vectors = await self.embed_texts([text])
        return vectors[0]


def create_embedder(settings: Settings) -> Embedder:
    """Select LiteLLM remote embedder or deterministic local embedder from settings."""
    if settings.embedding_provider == "local" or settings.llm_mode == "demo":
        return LocalSemanticEmbedder(dim=settings.embedding_dim)
    if settings.embedding_provider == "litellm" or (
        settings.embedding_provider == "auto" and settings.openai_api_key
    ):
        return LiteLLMEmbedder(
            model="text-embedding-3-small",
            dim=settings.embedding_dim,
            api_key=settings.openai_api_key,
        )
    return LocalSemanticEmbedder(dim=settings.embedding_dim)
