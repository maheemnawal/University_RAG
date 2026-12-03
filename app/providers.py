"""Embedding + chat providers behind one small interface."""
import hashlib
import os
import re

import numpy as np
from langchain_core.embeddings import Embeddings

from . import config


class ModelError(RuntimeError):
    """Provider failure (timeout, auth, quota, network). Mapped to HTTP 502 by the API."""


def _client(provider: str):
    from openai import AzureOpenAI, OpenAI

    if provider == "openai":
        return OpenAI()
    if provider == "ollama":
        return OpenAI(base_url=config.OLLAMA_URL, api_key="ollama")
    if provider == "azure":
        endpoint = os.environ["AZURE_OPENAI_ENDPOINT"].rstrip("/")
        key = os.environ["AZURE_OPENAI_API_KEY"]
        version = os.getenv("AZURE_OPENAI_API_VERSION", "").strip().lower()
        if version in ("", "v1") or endpoint.endswith("/openai/v1"):
            return OpenAI(base_url=endpoint.removesuffix("/openai/v1") + "/openai/v1", api_key=key)
        return AzureOpenAI(azure_endpoint=endpoint, api_key=key, api_version=version)
    raise ValueError(f"Unsupported provider: {provider}")


def embed_tag() -> str:
    """Short id of the embedding setup; part of the Chroma collection name."""
    return hashlib.md5(f"{config.EMBED_PROVIDER}:{config.EMBED_MODEL}".encode()).hexdigest()[:8]


class AppEmbeddings(Embeddings):
    _st = None

    @classmethod
    def _sbert(cls, texts):
        if cls._st is None:
            from sentence_transformers import SentenceTransformer

            cls._st = SentenceTransformer(config.EMBED_MODEL)
        return cls._st.encode(
            texts, normalize_embeddings=True, batch_size=32, show_progress_bar=False
        ).tolist()

    @staticmethod
    def _hash(texts):
        from sklearn.feature_extraction.text import HashingVectorizer

        hv = HashingVectorizer(analyzer="char_wb", ngram_range=(3, 5), n_features=2048,
                               alternate_sign=False, norm="l2")
        return hv.transform(texts).toarray().astype("float32").tolist()

    def embed_documents(self, texts):
        if not texts:
            return []
        p = config.EMBED_PROVIDER
        try:
            if p == "sbert":
                return self._sbert(texts)
            if p == "hash":
                return self._hash(texts)
            client, out = _client(p), []
            for i in range(0, len(texts), 64):
                resp = client.embeddings.create(model=config.EMBED_MODEL, input=texts[i:i + 64])
                out.extend(d.embedding for d in resp.data)
            arr = np.array(out, dtype="float32")
            arr /= np.maximum(np.linalg.norm(arr, axis=1, keepdims=True), 1e-12)
            return arr.tolist()
        except Exception as e: 
            raise ModelError(f"Embedding failed: {type(e).__name__}: {e}") from e

    def embed_query(self, text):
        return self.embed_documents([text])[0]


# ---- chat ----------------------------------------------------------------
_STOP = set("a an the of to in on for is are was were be do does did how what which who when "
            "where why can i my we our you your it its and or at by with from per".split())


def _words(text):
    return {w.rstrip("s") for w in re.findall(r"[a-z0-9]+", text.lower()) if w not in _STOP}


def _mock_chat(messages):
    """Offline extractive stand-in (NOT a language model). For tests only."""
    user = messages[-1]["content"]
    context, sep, question = user.rpartition("Question:")
    if not sep:
        return config.NO_ANSWER
    blocks = re.findall(r"\[(S\d+)\][^\n]*\n(.*?)(?=\n\[S\d+\]|\Z)", context, flags=re.S)
    qw, best, best_score = _words(question), None, 0.0
    for label, text in blocks:
        for sent in re.split(r"(?<=[.!?])\s+|\n+", text):
            score = len(qw & _words(sent)) / max(len(qw), 1)
            if score > best_score:
                best, best_score = (label, sent.strip()), score
    return f"{best[1]} [{best[0]}]" if best and best_score >= 0.3 else config.NO_ANSWER


def chat(messages: list[dict], temperature: float = 0.0) -> str:
    p = config.LLM_PROVIDER
    if p == "mock":
        return _mock_chat(messages)
    try:
        resp = _client(p).chat.completions.create(
            model=config.CHAT_MODEL, messages=messages,
            temperature=temperature, timeout=config.LLM_TIMEOUT)
        return resp.choices[0].message.content or ""
    except Exception as e:  # noqa: BLE001
        raise ModelError(f"Chat model failed: {type(e).__name__}: {e}") from e
