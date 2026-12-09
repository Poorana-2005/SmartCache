import logging
import time
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from app import config, db, llm
from app.cache import CacheManager, is_time_sensitive
from app.embeddings import embed

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("smartcache")

cache: CacheManager | None = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global cache
    db.init_db()
    cache = CacheManager()
    log.info("Ready. LLM model: %s, cached entries: %s", llm.model_name(), cache.index.size())
    yield


app = FastAPI(title="SmartCache", lifespan=lifespan)


class QueryRequest(BaseModel):
    query: str = Field(max_length=config.MAX_QUERY_CHARS)
    namespace: str = "default"
    bypass_cache: bool = False


class QueryResponse(BaseModel):
    answer: str
    source: str  # "cache" or "llm"
    similarity: float
    entry_id: int | None
    latency_ms: float


def _ms(start: float) -> float:
    return round((time.perf_counter() - start) * 1000, 1)


@app.post("/query", response_model=QueryResponse)
def query(req: QueryRequest):
    start = time.perf_counter()
    q = req.query.strip()
    if not q:
        raise HTTPException(422, detail={"code": "empty_query", "message": "Query must not be empty"})

    time_sensitive = is_time_sensitive(q)
    skip_lookup = req.bypass_cache or time_sensitive
    vec = None if time_sensitive else embed(q)
    entry, sim = (None, 0.0)
    if not skip_lookup:
        entry, sim = cache.lookup(vec, req.namespace)

    if entry:
        ms = _ms(start)
        db.log_request(q, "hit", sim, entry["id"], ms, False)
        log.info("HIT  sim=%.3f %sms  %s", sim, ms, q[:60])
        return QueryResponse(answer=entry["response"], source="cache", similarity=round(sim, 4),
                             entry_id=entry["id"], latency_ms=ms)

    try:
        answer = llm.generate(q)
    except llm.LLMError as e:
        db.log_request(q, "error", sim, None, _ms(start), True, str(e))
        raise HTTPException(502, detail={"code": "llm_error", "message": str(e)})

    entry_id = None if time_sensitive else cache.store(q, vec, answer, req.namespace)
    ms = _ms(start)
    db.log_request(q, "bypass" if skip_lookup else "miss", sim, entry_id, ms, True)
    log.info("MISS best_sim=%.3f %sms  %s", sim, ms, q[:60])
    return QueryResponse(answer=answer, source="llm", similarity=round(sim, 4),
                         entry_id=entry_id, latency_ms=ms)


@app.get("/stats")
def stats():
    return db.stats()


@app.get("/logs")
def logs(limit: int = 200):
    return db.recent_logs(min(limit, 1000))


@app.get("/health")
def health():
    return {"status": "ok", "llm_model": llm.model_name(), "index_size": cache.index.size(),
            "db_entries": db.count_entries()}


@app.delete("/cache")
def clear_cache(namespace: str | None = None):
    return {"removed": cache.clear(namespace)}
