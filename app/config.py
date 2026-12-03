"""Central configuration. Everything comes from environment variables (.env)."""
import os
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")

DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
META_PATH = DATA_DIR / "metadata.csv"
EVAL_DIR = DATA_DIR / "eval"
STORAGE_DIR = ROOT / "storage"
CHROMA_DIR = STORAGE_DIR / "chroma"
MANIFEST_PATH = STORAGE_DIR / "manifest.json"
RESULTS_DIR = ROOT / "results"
for _d in (RAW_DIR, EVAL_DIR, STORAGE_DIR, RESULTS_DIR):
    _d.mkdir(parents=True, exist_ok=True)
LLM_PROVIDER = os.getenv("LLM_PROVIDER", "openai").lower()
EMBED_PROVIDER = os.getenv("EMBED_PROVIDER", "sbert").lower()
CHAT_MODEL = os.getenv("CHAT_MODEL", "gpt-4o-mini") 
EMBED_MODEL = os.getenv("EMBED_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434/v1")
LLM_TIMEOUT = int(os.getenv("LLM_TIMEOUT", "30"))
CHUNK_CONFIGS = {"A": (300, 50), "B": (600, 100), "C": (1000, 150)}
DEFAULT_CONFIG = os.getenv("CHUNK_CONFIG", "B").upper()
MIN_DENSE_SCORE = float(os.getenv("MIN_DENSE_SCORE", "0.30"))  
RRF_K = 60

MAX_QUESTION_CHARS = 500
MAX_UPLOAD_MB = 5
ALLOWED_EXT = {".pdf", ".docx", ".txt", ".md", ".csv"}

ROLE_ACCESS = {
    "student": {"public"},
    "faculty": {"public", "faculty"},
    "admin": {"public", "faculty", "admin"},
}
UPLOAD_ROLES = {"faculty", "admin"}

NO_ANSWER = "I don't know based on the provided documents."


def load_api_keys() -> dict[str, str]:
    """API_KEYS='key1:student,key2:faculty,key3:admin' -> {key: role}."""
    keys = {}
    for pair in os.getenv("API_KEYS", "").split(","):
        if ":" in pair:
            key, role = pair.strip().split(":", 1)
            if key and role in ROLE_ACCESS:
                keys[key] = role
    return keys
