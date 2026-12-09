import threading

import faiss
import numpy as np

DIM = 384  # all-MiniLM-L6-v2


class VectorIndex:
    """FAISS flat inner-product index. IDs match cache_entries.id in SQLite."""

    def __init__(self):
        self._index = faiss.IndexIDMap(faiss.IndexFlatIP(DIM))
        self._lock = threading.Lock()

    def add(self, entry_id: int, vec: np.ndarray):
        with self._lock:
            self._index.add_with_ids(vec.reshape(1, -1), np.array([entry_id], dtype="int64"))

    def remove(self, ids):
        if ids:
            with self._lock:
                self._index.remove_ids(np.array(ids, dtype="int64"))

    def search(self, vec: np.ndarray, k: int = 5):
        with self._lock:
            if self._index.ntotal == 0:
                return []
            scores, ids = self._index.search(vec.reshape(1, -1), min(k, self._index.ntotal))
        return [(int(i), float(s)) for i, s in zip(ids[0], scores[0]) if i != -1]

    def size(self) -> int:
        return self._index.ntotal
