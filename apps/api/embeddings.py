import hashlib
import logging
from typing import List

import numpy as np

from config import get_settings

logger = logging.getLogger(__name__)

_DEFAULT_EMBED_MODEL = "nomic-embed-text"


def _embed_via_ollama(texts: List[str], model: str) -> List[List[float]]:
    import ollama

    settings = get_settings()
    client = ollama.Client(host=settings.ollama_host, timeout=settings.ollama_timeout)
    vectors: List[List[float]] = []
    try:
        for text in texts:
            res = client.embeddings(model=model, prompt=text)
            if isinstance(res, dict):
                vec = res.get("embedding")
            else:
                vec = getattr(res, "embedding", None)
            if not vec:
                raise RuntimeError(f"Model embed '{model}' tidak mengembalikan embedding.")
            vectors.append([float(v) for v in vec])
        return vectors
    finally:
        close = getattr(client, "close", None)
        if callable(close):
            try:
                close()
            except Exception:
                pass
        else:
            inner = getattr(client, "_client", None)
            inner_close = getattr(inner, "close", None)
            if callable(inner_close):
                try:
                    inner_close()
                except Exception:
                    pass


def _embed_hashing(texts: List[str]) -> List[List[float]]:
    settings = get_settings()
    dim = settings.embed_dim
    vectors: List[List[float]] = []
    for text in texts:
        vec = [0.0] * dim
        tokens = text.lower().split()
        for token in tokens:
            idx = int(hashlib.md5(token.encode("utf-8")).hexdigest(), 16) % dim
            vec[idx] += 1.0
        norm = float(np.linalg.norm(vec))
        if norm > 0:
            vec = [v / norm for v in vec]
        vectors.append(vec)
    return vectors


def embed_texts(texts: List[str]) -> List[List[float]]:
    if not texts:
        return []
    settings = get_settings()
    model = settings.embed_model or _DEFAULT_EMBED_MODEL
    try:
        return _embed_via_ollama(texts, model)
    except Exception as exc:
        logger.warning("Embedding via Ollama gagal (%s); fallback ke hashing embed.", exc)
        return _embed_hashing(texts)


def embed_one(text: str) -> List[float]:
    return embed_texts([text])[0]
