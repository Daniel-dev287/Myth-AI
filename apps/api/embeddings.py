"""Embedding leksikal lokal untuk RAG tanpa model eksternal.

Myth AI tidak lagi menjalankan server embedding (Ollama dihapus), dan 9Router
tidak menyediakan model embedding. Teks diubah menjadi vektor bag-of-words
yang dinormalisasi (hashing trick) sehingga pencarian tetap berbasis kata
kunci tanpa dependensi atau RAM tambahan.
"""

from __future__ import annotations

import hashlib
import re
from typing import List

import numpy as np

from config import get_settings

_TOKEN_RE = re.compile(r"[0-9a-zA-Z\u00C0-\u024F]+", re.UNICODE)


def _tokenize(text: str) -> List[str]:
    return _TOKEN_RE.findall((text or "").lower())


def _embed_lexical(texts: List[str]) -> List[List[float]]:
    settings = get_settings()
    dim = settings.embed_dim
    vectors: List[List[float]] = []
    for text in texts:
        vec = [0.0] * dim
        tokens = _tokenize(text)
        # Unigram + bigram memberi sedikit konteks lokal untuk pencarian frasa.
        for token in tokens:
            idx = int(hashlib.md5(token.encode("utf-8")).hexdigest(), 16) % dim
            vec[idx] += 1.0
        for first, second in zip(tokens, tokens[1:]):
            bigram = f"{first} {second}"
            idx = int(hashlib.md5(bigram.encode("utf-8")).hexdigest(), 16) % dim
            vec[idx] += 0.5
        norm = float(np.linalg.norm(vec))
        if norm > 0:
            vec = [v / norm for v in vec]
        vectors.append(vec)
    return vectors


def embed_texts(texts: List[str]) -> List[List[float]]:
    if not texts:
        return []
    return _embed_lexical(texts)


def embed_one(text: str) -> List[float]:
    return embed_texts([text])[0]
