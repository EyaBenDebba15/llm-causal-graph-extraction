"""One deterministic call to an OpenAI-compatible chat endpoint."""
from openai import OpenAI

from . import config

_client = None


def call_llm(prompt: str) -> str:
    global _client
    if _client is None:
        _client = OpenAI(base_url=config.LLM_BASE_URL, api_key=config.LLM_API_KEY)
    response = _client.chat.completions.create(
        model=config.LLM_MODEL,
        messages=[{"role": "user", "content": prompt}],
        temperature=config.TEMPERATURE,
        max_tokens=8192,
        timeout=config.LLM_TIMEOUT,
    )
    return (response.choices[0].message.content or "").strip()
