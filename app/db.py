import os
import sqlite3
import time
from contextlib import contextmanager

from app import config

SCHEMA = """
CREATE TABLE IF NOT EXISTS cache_entries(
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  query_text TEXT NOT NULL,
  embedding BLOB NOT NULL,
  response TEXT NOT NULL,
  model_name TEXT NOT NULL,
  prompt_version TEXT NOT NULL,
  namespace TEXT NOT NULL DEFAULT 'default',
  created_at REAL NOT NULL,
  expires_at REAL NOT NULL,
  hit_count INTEGER NOT NULL DEFAULT 0,
  last_hit_at REAL
);
CREATE TABLE IF NOT EXISTS request_log(
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  timestamp REAL NOT NULL,
  query_text TEXT,
  outcome TEXT NOT NULL,
  similarity REAL,
  matched_entry_id INTEGER,
  latency_ms REAL,
  llm_called INTEGER NOT NULL DEFAULT 0,
  error_message TEXT
);
"""


@contextmanager
def conn():
    folder = os.path.dirname(config.DB_PATH)
    if folder:
        os.makedirs(folder, exist_ok=True)
    c = sqlite3.connect(config.DB_PATH)
    c.row_factory = sqlite3.Row
    try:
        yield c
        c.commit()
    finally:
        c.close()


def init_db():
    with conn() as c:
        c.executescript(SCHEMA)


def insert_entry(query, emb_bytes, response, model, prompt_version, namespace, created, expires):
    with conn() as c:
        cur = c.execute(
            "INSERT INTO cache_entries(query_text, embedding, response, model_name, prompt_version,"
            " namespace, created_at, expires_at) VALUES(?,?,?,?,?,?,?,?)",
            (query, emb_bytes, response, model, prompt_version, namespace, created, expires),
        )
        return cur.lastrowid


def get_entry(entry_id):
    with conn() as c:
        row = c.execute("SELECT * FROM cache_entries WHERE id=?", (entry_id,)).fetchone()
        return dict(row) if row else None


def record_hit(entry_id):
    with conn() as c:
        c.execute(
            "UPDATE cache_entries SET hit_count=hit_count+1, last_hit_at=? WHERE id=?",
            (time.time(), entry_id),
        )


def load_embeddings():
    with conn() as c:
        return [(r["id"], r["embedding"]) for r in c.execute("SELECT id, embedding FROM cache_entries")]


def count_entries():
    with conn() as c:
        return c.execute("SELECT COUNT(*) FROM cache_entries").fetchone()[0]


def delete_expired():
    with conn() as c:
        ids = [r["id"] for r in c.execute("SELECT id FROM cache_entries WHERE expires_at<=?", (time.time(),))]
        c.executemany("DELETE FROM cache_entries WHERE id=?", [(i,) for i in ids])
    return ids


def evict_lru(n):
    with conn() as c:
        ids = [
            r["id"]
            for r in c.execute(
                "SELECT id FROM cache_entries ORDER BY COALESCE(last_hit_at, created_at) ASC LIMIT ?", (n,)
            )
        ]
        c.executemany("DELETE FROM cache_entries WHERE id=?", [(i,) for i in ids])
    return ids


def delete_entries(namespace=None):
    with conn() as c:
        if namespace:
            ids = [r["id"] for r in c.execute("SELECT id FROM cache_entries WHERE namespace=?", (namespace,))]
        else:
            ids = [r["id"] for r in c.execute("SELECT id FROM cache_entries")]
        c.executemany("DELETE FROM cache_entries WHERE id=?", [(i,) for i in ids])
    return ids


def log_request(query, outcome, similarity, entry_id, latency_ms, llm_called, error=None):
    with conn() as c:
        c.execute(
            "INSERT INTO request_log(timestamp, query_text, outcome, similarity, matched_entry_id,"
            " latency_ms, llm_called, error_message) VALUES(?,?,?,?,?,?,?,?)",
            (time.time(), query, outcome, similarity, entry_id, latency_ms, int(llm_called), error),
        )


def recent_logs(limit=200):
    with conn() as c:
        rows = c.execute(
            "SELECT id, timestamp, query_text, outcome, similarity, latency_ms, llm_called"
            " FROM request_log ORDER BY id DESC LIMIT ?",
            (limit,),
        ).fetchall()
    return [dict(r) for r in reversed(rows)]


def stats():
    with conn() as c:
        def one(sql):
            return c.execute(sql).fetchone()[0]

        hits = one("SELECT COUNT(*) FROM request_log WHERE outcome='hit'")
        misses = one("SELECT COUNT(*) FROM request_log WHERE outcome='miss'")
        avg_hit = one("SELECT AVG(latency_ms) FROM request_log WHERE outcome='hit'")
        avg_llm = one("SELECT AVG(latency_ms) FROM request_log WHERE llm_called=1")
        entries = one("SELECT COUNT(*) FROM cache_entries")
    total = hits + misses
    return {
        "hits": hits,
        "misses": misses,
        "hit_rate": round(hits / total, 4) if total else 0.0,
        "avg_hit_latency_ms": round(avg_hit, 1) if avg_hit else None,
        "avg_llm_latency_ms": round(avg_llm, 1) if avg_llm else None,
        "llm_calls_avoided": hits,
        "estimated_cost_saved_usd": round(hits * config.COST_PER_CALL_USD, 6),
        "cached_entries": entries,
    }
