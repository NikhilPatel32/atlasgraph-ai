from math import isfinite
from threading import Lock

from fastembed import TextEmbedding


class EmbeddingService:

    def __init__(self, model_name: str, dimension: int):

        self.dimension = dimension
        self.model_name = model_name
        self._lock = Lock()

        self.model = TextEmbedding(model_name=model_name, threads=2)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:

        if not texts:
            return []

        with self._lock:

            vectors = list(self.model.passage_embed(texts, batch_size=16))

        return [self._validate_vector(vector.tolist()) for vector in vectors]

    def embed_query(self, text: str) -> list[float]:

        if not text.strip():
            raise ValueError("Query cannot be empty")

        with self._lock:

            vector = next(iter(self.model.query_embed(text)))

        return self._validate_vector(vector.tolist())

    def _validate_vector(self, vector: list[float]) -> list[float]:

        if len(vector) != self.dimension:
            raise ValueError("Unexpected embedding dimension")

        if not all(isfinite(value) for value in vector):
            raise ValueError("Embedding contains invalid values")

        if not any(vector):
            raise ValueError("Embedding cannot be a zero vector")

        return vector
