"""Fake stand-ins used by the tests (no internet, no API key, instant)."""
import zlib

import numpy as np

from rag.bm25 import tokenize


def fake_embed(texts):
    """A tiny stand-in for the real embedding model, so tests run offline and fast."""
    vectors = np.zeros((len(texts), 1024), dtype=np.float32)
    for row, text in enumerate(texts):
        for word in tokenize(text.replace("query:", "").replace("passage:", "")):
            vectors[row, zlib.crc32(word.encode()) % 1024] += 1
    return vectors
