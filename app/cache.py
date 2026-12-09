import re
import time

import numpy as np

from app import config, db, llm
from app.vector_index import VectorIndex

TIME_WORDS = re.compile(
    r"\b(today|now|tonight|tomorrow|yesterday|latest|current|currently|recent|recently"
    r"|this week|this month|right now)\b",
    re.I,
)


def is_time_sensitive(query: str) -> bool:
    """Rule-based MVP check: these queries are never served from or saved to the cache."""
    return bool(TIME_WORDS.search(query))


class CacheManager:
    def __init__(self):
        self.index = VectorIndex()
        self.load()

    def load(self):
        """Rebuild the FAISS index from SQLite so the cache survives restarts."""
        db.delete_expired()
        for entry_id, blob in db.load_embeddings():
            self.index.add(entry_id, np.frombuffer(blob, dtype="float32"))

    def lookup(self, vec, namespace="default"):
        """Return (entry or None, best_similarity)."""
        best = 0.0
        for entry_id, score in self.index.search(vec, k=5):
            entry = db.get_entry(entry_id)
            if not entry:
                continue
            best = max(best, score)
            if (
                score >= config.SIMILARITY_THRESHOLD
                and entry["expires_at"] > time.time()
                and entry["model_name"] == llm.model_name()
                and entry["prompt_version"] == config.PROMPT_VERSION
                and entry["namespace"] == namespace
            ):
                db.record_hit(entry_id)
                return entry, score
        return None, best

    def store(self, query, vec, response, namespace="default"):
        now = time.time()
        entry_id = db.insert_entry(
            query, vec.tobytes(), response, llm.model_name(),
            config.PROMPT_VERSION, namespace, now, now + config.TTL_SECONDS,
        )
        self.index.add(entry_id, vec)
        over = db.count_entries() - config.MAX_ENTRIES
        if over > 0:
            self.index.remove(db.evict_lru(over))
        return entry_id

    def clear(self, namespace=None):
        ids = db.delete_entries(namespace)
        self.index.remove(ids)
        return len(ids)
