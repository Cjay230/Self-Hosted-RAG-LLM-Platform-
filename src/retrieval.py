"""Retrieval: find the chunks most relevant to a query.

Three methods:
- tfidf:  exact word overlap. Strong on names, numbers and dates.
- dense:  multilingual-e5-small embeddings in a FAISS index. Matches meaning,
          including across languages (Arabic question, English chunk).
- hybrid: both, with scores normalized and then averaged.
"""

import hashlib
import json
import os

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CHUNKS_PATH = os.path.join(REPO_ROOT, "chunks.jsonl")
EMBEDDINGS_PATH = os.path.join(REPO_ROOT, "embeddings.npy")
# The hash of the chunks.jsonl the cached embeddings were computed from. It
# lives in a small text file next to embeddings.npy because a .npy file holds
# one array and nothing else.
EMBEDDINGS_HASH_PATH = os.path.join(REPO_ROOT, "embeddings.sha256")
DENSE_MODEL_NAME = "intfloat/multilingual-e5-small"

# Built on the first call and reused, so we read chunks.jsonl, fit the
# vectorizer and load the model once per session instead of on every query.
# If chunks.jsonl is rebuilt, restart the Python session to pick up the new
# chunks.
_chunks = None
_vectorizer = None
_matrix = None
_model = None
_faiss_index = None


def load_chunks():
    global _chunks
    if _chunks is not None:
        return

    _chunks = []
    with open(CHUNKS_PATH, encoding="utf-8") as f:
        for line in f:
            _chunks.append(json.loads(line))


def load_tfidf_index():
    global _vectorizer, _matrix
    load_chunks()
    if _vectorizer is not None:
        return

    # The default token pattern is Unicode-aware, so Arabic and French words
    # are tokenized too. TF-IDF only matches the same words, though, so an
    # Arabic question will not find an English chunk. That is what the dense
    # multilingual model is for.
    _vectorizer = TfidfVectorizer()
    _matrix = _vectorizer.fit_transform([chunk["text"] for chunk in _chunks])


def hash_chunks_file():
    # Hash the file's bytes, so any change to any chunk (its text, the order,
    # a new document) gives a new hash and forces the embeddings to be redone.
    with open(CHUNKS_PATH, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def load_dense_index():
    global _model, _faiss_index
    load_chunks()
    if _faiss_index is not None:
        return

    # Loaded even when the embeddings are cached, because every query still
    # has to be embedded.
    _model = SentenceTransformer(DENSE_MODEL_NAME)

    current_hash = hash_chunks_file()
    saved_hash = None
    if os.path.exists(EMBEDDINGS_PATH) and os.path.exists(EMBEDDINGS_HASH_PATH):
        with open(EMBEDDINGS_HASH_PATH, encoding="utf-8") as f:
            saved_hash = f.read().strip()

    if saved_hash == current_hash:
        embeddings = np.load(EMBEDDINGS_PATH)
    else:
        # e5 was trained with a "passage: " prefix on the texts being searched
        # and "query: " on the question (model card, FAQ 1). Leaving them out
        # raises no error, it just quietly gives worse rankings.
        passages = []
        for chunk in _chunks:
            passages.append("passage: " + chunk["text"])
        # normalize_embeddings=True makes every vector length 1, so the inner
        # product the index computes below is exactly cosine similarity.
        embeddings = _model.encode(passages, normalize_embeddings=True)
        embeddings = np.asarray(embeddings, dtype="float32")
        np.save(EMBEDDINGS_PATH, embeddings)
        with open(EMBEDDINGS_HASH_PATH, "w", encoding="utf-8") as f:
            f.write(current_hash)

    # IndexFlatIP compares the query with every stored vector: exact search,
    # no approximation. With about 100 chunks that takes microseconds, so an
    # approximate index (IVF, HNSW) would only add tuning and cost accuracy.
    _faiss_index = faiss.IndexFlatIP(embeddings.shape[1])
    _faiss_index.add(embeddings)


def tfidf_scores(query):
    """Cosine similarity between the query and every chunk, in chunk order."""
    load_tfidf_index()
    query_vector = _vectorizer.transform([query])

    # Cosine similarity rather than the raw dot product: the dot product grows
    # with the length of the vectors, so a long chunk that repeats common words
    # would outscore a short chunk that matches the query better. Cosine divides
    # by both lengths and only measures how similar the word mix is. Our chunks
    # range from 47 to 149 words, so this matters. (TfidfVectorizer already
    # L2-normalizes rows by default, which makes the two equal here, but using
    # cosine_similarity keeps the ranking correct if that setting changes.)
    return cosine_similarity(query_vector, _matrix)[0]


def dense_scores(query):
    """Cosine similarity between the query and every chunk, in chunk order."""
    load_dense_index()
    query_vector = _model.encode(["query: " + query], normalize_embeddings=True)
    query_vector = np.asarray(query_vector, dtype="float32")

    # FAISS returns results sorted best first. Asking for every chunk and
    # putting each score back at its chunk's position gives an array in the
    # same order as tfidf_scores(), which hybrid needs to combine the two.
    n = len(_chunks)
    found_scores, found_ids = _faiss_index.search(query_vector, n)
    scores = np.zeros(n)
    for score, chunk_index in zip(found_scores[0], found_ids[0]):
        scores[chunk_index] = score
    return scores


def min_max(values):
    """Rescale so the lowest value becomes 0 and the highest becomes 1."""
    low = min(values)
    high = max(values)
    if high == low:
        # Every candidate scored the same, so this method cannot tell them
        # apart. Give them all 0 so it leaves the ranking to the other method.
        return [0.0 for _ in values]

    rescaled = []
    for v in values:
        rescaled.append((v - low) / (high - low))
    return rescaled


def hybrid_scores(query, k):
    """Returns (candidate chunk indices, combined score for each candidate)."""
    tfidf = tfidf_scores(query)
    dense = dense_scores(query)

    # The candidates are each method's own top k, merged. A chunk that only
    # one method retrieved still gets a score from the other, because both
    # score arrays cover every chunk.
    all_indices = range(len(_chunks))
    top_tfidf = sorted(all_indices, key=lambda i: tfidf[i], reverse=True)[:k]
    top_dense = sorted(all_indices, key=lambda i: dense[i], reverse=True)[:k]
    candidates = []
    for i in top_tfidf + top_dense:
        if i not in candidates:
            candidates.append(i)

    # Why normalize before averaging: the two scores live on different
    # scales. TF-IDF cosine is 0 when no word matches and rarely passes 0.5.
    # e5 cosine sits between about 0.7 and 1.0 for almost any pair of texts
    # (model card, FAQ 3), so what separates a good chunk from a bad one is a
    # gap of maybe 0.05. Averaging raw scores would let TF-IDF's wide spread
    # decide the order alone, and dense would barely count, which is exactly
    # backwards for an Arabic question about an English chunk, where TF-IDF
    # scores everything 0. Min-max over the candidates maps each method's
    # best candidate to 1 and worst to 0, so both get an equal vote.
    tfidf_norm = min_max([tfidf[i] for i in candidates])
    dense_norm = min_max([dense[i] for i in candidates])

    combined = []
    for j in range(len(candidates)):
        combined.append((tfidf_norm[j] + dense_norm[j]) / 2)
    return candidates, combined


def retrieve(query: str, k: int = 5, method: str = "hybrid") -> list[dict]:
    """method is "tfidf", "dense" or "hybrid".
    Returns k chunk records, each with an added "score" float, best first."""
    if method == "tfidf":
        scores = tfidf_scores(query)
        candidates = list(range(len(scores)))
        candidate_scores = list(scores)
    elif method == "dense":
        scores = dense_scores(query)
        candidates = list(range(len(scores)))
        candidate_scores = list(scores)
    elif method == "hybrid":
        candidates, candidate_scores = hybrid_scores(query, k)
    else:
        raise ValueError(f"unknown method: {method}")

    # Highest score first. Asking for more than we have returns everything.
    order = sorted(range(len(candidates)), key=lambda j: candidate_scores[j],
                   reverse=True)

    results = []
    for j in order[:k]:
        # Copy so adding "score" does not change the cached chunk records.
        record = dict(_chunks[candidates[j]])
        record["score"] = float(candidate_scores[j])
        results.append(record)
    return results
