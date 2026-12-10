"""
Install with: python -m pip install sentence-transformers faiss-cpu numpy
 python vector_store.py to run example
"""

import re
import sys
import zlib

import numpy as np

try:
    import faiss
except ImportError:
    # FAISS missing or its compiled library blocked by a security policy.
    faiss = None
    print("Warning: FAISS unavailable, using NumPy search instead.", file=sys.stderr)
try:
    from sentence_transformers import SentenceTransformer
except (ImportError, OSError):
    # sentence-transformers / PyTorch missing or blocked by a security policy.
    SentenceTransformer = None
    print("Warning: sentence-transformers unavailable, using keyword (TF-IDF) "
          "search instead.", file=sys.stderr)


class _NumpyIndex:
    """Drop-in for faiss.IndexFlatIP: exact inner-product (cosine) search."""

    def __init__(self, dim):
        self.vectors = np.empty((0, dim), dtype=np.float32)

    @property
    def ntotal(self):
        return len(self.vectors)

    def add(self, vectors):
        self.vectors = np.vstack([self.vectors, vectors])

    def search(self, queries, k):
        scores = queries @ self.vectors.T
        order = np.argsort(-scores, axis=1)[:, :k]
        return np.take_along_axis(scores, order, axis=1), order


_STOPWORDS = set(
    "a an the and or of to in on for with is are was were be been it this that "
    "these those as at by from into than then so such can will would should may "
    "might do does did has have had not no which who what when where how why we "
    "you they he she i its their our your his her them if but also about over".split()
)


class _TfidfModel:
    """Keyword search fallback: hashed TF-IDF vectors, NumPy only.

    Same interface as SentenceTransformer.encode(), but it matches shared
    WORDS, not meaning (a weaker but dependable substitute).
    """

    DIM = 4096  # hash buckets

    @staticmethod
    def _tokens(text):
        tokens = []
        for word in re.findall(r"[a-z0-9]+", text.lower()):
            if word in _STOPWORDS:
                continue
            for suffix in ("ing", "ed", "es", "s"):  # crude stemming
                if word.endswith(suffix) and len(word) > len(suffix) + 3:
                    word = word[: -len(suffix)]
                    break
            tokens.append(word)
        return tokens

    def _counts(self, texts):
        counts = np.zeros((len(texts), self.DIM), dtype=np.float32)
        for row, text in enumerate(texts):
            for word in self._tokens(text):
                counts[row, zlib.crc32(word.encode()) % self.DIM] += 1
        return counts

    def fit(self, texts):
        """Learn how rare each word is across the uploaded passages."""
        document_freq = (self._counts(texts) > 0).sum(axis=0)
        self.idf = (np.log((1 + len(texts)) / (1 + document_freq)) + 1).astype(np.float32)

    def encode(self, texts, normalize_embeddings=True, convert_to_numpy=True,
               show_progress_bar=False):
        counts = self._counts(texts)
        weights = np.where(counts > 0, 1 + np.log(np.maximum(counts, 1)), 0) * self.idf
        norms = np.linalg.norm(weights, axis=1, keepdims=True)
        return weights / np.maximum(norms, 1e-9)


_MODELS = {}  # model name -> loaded model (loading takes several seconds)


def _load_model(model_name):
    if SentenceTransformer is None:
        return _TfidfModel()  # not cached: refitted for every upload
    if model_name not in _MODELS:
        _MODELS[model_name] = SentenceTransformer(model_name)
    return _MODELS[model_name]


class VectorStore:
    """Build once per collection of uploads and reuse for subsequent questions."""

    def __init__(self, chunks, model_name="sentence-transformers/all-MiniLM-L6-v2"):
        self.chunks = []
        passages = []
        owners = []
        for chunk in chunks:
            for field in ("source", "text"):
                if not isinstance(chunk.get(field), str) or not chunk[field].strip():
                    raise ValueError(f"Each chunk needs a nonempty {field}.")
            if type(chunk.get("page")) is not int or chunk["page"] < 1:
                raise ValueError("Each chunk needs a one-based integer page.")
            # Embed smaller passages so later parts of long chunks are searchable.
            words = chunk["text"].split()
            for start in range(0, len(words), 64):
                passages.append(" ".join(words[start:start + 80]))
                owners.append(len(self.chunks))
                if start + 80 >= len(words):
                    break
            self.chunks.append(dict(chunk))

        self.owners = owners
        self.index = None
        if passages:
            self.model = _load_model(model_name)
            if hasattr(self.model, "fit"):
                self.model.fit(passages)
            vectors = self._encode(passages)
            self.index = (faiss.IndexFlatIP(vectors.shape[1]) if faiss is not None
                          else _NumpyIndex(vectors.shape[1]))
            self.index.add(vectors)

    def _encode(self, texts):
        vectors = self.model.encode(texts, normalize_embeddings=True,
                                    convert_to_numpy=True, show_progress_bar=False)
        return np.ascontiguousarray(vectors, dtype=np.float32)

    def search(self, query, top_k=5, *, distinct_pages=False):
        """Return ranked chunks with cosine scores, optionally one per source/page."""
        if not isinstance(query, str) or not query.strip():
            raise ValueError("Enter a nonempty question.")
        if type(top_k) is not int or top_k < 1:
            raise ValueError("top_k must be a positive integer.")
        if self.index is None:
            return []

         
        scores, positions = self.index.search(self._encode([query]), self.index.ntotal)
        results = []
        seen = set()
        for score, position in zip(scores[0], positions[0]):
            owner = self.owners[position]
            chunk = self.chunks[owner]
            key = (chunk["source"], chunk["page"]) if distinct_pages else owner
            if key in seen:
                continue
            seen.add(key)
            results.append({**chunk, "score": float(score)})
            if len(results) == top_k:
                break
        return results


if __name__ == "__main__":
    notes = [
        {"source": "Networks.pdf", "page": 3, "text": "TCP delivers an ordered, reliable byte stream."},
        {"source": "Networks.pdf", "page": 5, "text": "UDP sends datagrams without guaranteeing delivery."},
        {"source": "Trees.pdf", "page": 2, "text": "Breadth-first search visits vertices level by level."},
    ]
    store = VectorStore(notes)
    for hit in store.search("Which protocol guarantees data arrives in order?", top_k=3):
        print(f"{hit['source']} p.{hit['page']} ({hit['score']:.3f})  {hit['text']}")
