import time

from app import config


class LLMError(Exception):
    pass


def model_name() -> str:
    if config.MOCK_LLM or not config.GEMINI_API_KEY:
        return "mock"
    return config.GEMINI_MODEL


_client = None


def generate(query: str) -> str:
    if model_name() == "mock":
        time.sleep(1.0)  # imitate LLM latency so the dashboard comparison is visible
        return f"[mock answer] You asked: {query}"

    global _client
    from google import genai

    if _client is None:
        _client = genai.Client(api_key=config.GEMINI_API_KEY)

    last_error = None
    for attempt in range(3):
        try:
            resp = _client.models.generate_content(model=config.GEMINI_MODEL, contents=query)
            if resp.text:
                return resp.text
            raise LLMError("Empty response from LLM")
        except Exception as e:  # noqa: BLE001
            last_error = e
            time.sleep(2**attempt)
    raise LLMError(str(last_error))
