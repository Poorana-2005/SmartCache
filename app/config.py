import os
from dotenv import load_dotenv

load_dotenv(override=True)

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
MOCK_LLM = os.getenv("MOCK_LLM", "false").lower() == "true"
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "all-MiniLM-L6-v2")
SIMILARITY_THRESHOLD = float(os.getenv("SIMILARITY_THRESHOLD", "0.85"))
TTL_SECONDS = int(os.getenv("TTL_SECONDS", "86400"))
MAX_ENTRIES = int(os.getenv("MAX_ENTRIES", "5000"))
PROMPT_VERSION = os.getenv("PROMPT_VERSION", "v1")
COST_PER_CALL_USD = float(os.getenv("COST_PER_CALL_USD", "0.0005"))
DB_PATH = os.getenv("DB_PATH", "data/smartcache.db")
MAX_QUERY_CHARS = 1000
