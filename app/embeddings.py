from functools import lru_cache

import numpy as np

from app import config


@lru_cache(maxsize=1)
def _model():
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(config.EMBEDDING_MODEL)


def embed(text: str) -> np.ndarray:
    """Return a normalised float32 vector, so cosine similarity == inner product."""
    vec = _model().encode([text], normalize_embeddings=True)[0]
    return np.ascontiguousarray(vec, dtype="float32")
