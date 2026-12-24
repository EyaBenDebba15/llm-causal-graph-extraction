"""Settings shared by every stage. Any OpenAI-compatible server works (vLLM, Ollama)."""
import os

LLM_BASE_URL = os.getenv("LLM_BASE_URL", "http://localhost:8000/v1")
LLM_API_KEY = os.getenv("LLM_API_KEY", "none")
LLM_MODEL = os.getenv("LLM_MODEL", "openai/gpt-oss-20b")
LLM_TIMEOUT = 120
TEMPERATURE = 0.0

CHUNK_SIZE = 700        # characters
CHUNK_OVERLAP = 150     # characters
FUZZY_THRESHOLD = 80    # minimum similarity (0-100) for names and quotes
R2_GAIN = 0.05          # R² gain needed to prefer a curve over a straight line
