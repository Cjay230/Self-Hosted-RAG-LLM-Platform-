# What it does: finds the chunks most relevant to a question, by keywords (tfidf), meaning (dense) or both (hybrid).
# What goes in: a question, how many chunks (k), the method, and whether confidential chunks are allowed.
# What comes out: the k best chunk records, best first, each with a score; or Recall@k over a question set.
"""S5: retrieval. One switchable entry point: retrieve(query, k, method) with method in tfidf, dense, hybrid."""
import os                                                          # paths
import numpy as np, pandas as pd                                   # score arrays and the chunk table
from sklearn.feature_extraction.text import TfidfVectorizer        # sparse keyword vectors
from src.common import DATA, read_jsonl, norm_text                 # data folder, loader, text normalization

E5_NAME = 'intfloat/multilingual-e5-small'                         # multilingual: an English question can find an Arabic chunk
_INDEX = None                                                      # default index over data/chunks.jsonl
_mm = lambda s: (s - s.min()) / (s.max() - s.min() + 1e-9)         # min-max normalization to 0..1


class Index:
    """Holds the chunks plus a TF-IDF matrix and (when available) an e5 + FAISS dense index."""

    def __init__(self, chunks, dense=True):
        self.df = pd.DataFrame(chunks).reset_index(drop=True)      # one row per chunk
        self.tfidf = TfidfVectorizer(preprocessor=norm_text, ngram_range=(1, 2), sublinear_tf=True, min_df=1)  # words and pairs, log counts
        self.X = self.tfidf.fit_transform(self.df.text)            # chunk x term matrix, rows L2-normalized
        self.enc = self.faiss = None                               # dense parts stay empty until loaded
        if dense: self._build_dense()                              # try to build the dense index

    def _build_dense(self):
        """Embed every chunk with multilingual-e5-small and store the vectors in a FAISS inner-product index."""
        try:
            import faiss                                           # fast nearest-neighbour search
            from sentence_transformers import SentenceTransformer  # encoder library
            self.enc = SentenceTransformer(E5_NAME)                # downloads about 470 MB on first use
            V = self.enc.encode(['passage: ' + t for t in self.df.text], normalize_embeddings=True, show_progress_bar=False)  # e5 expects "passage: "
            index = faiss.IndexFlatIP(V.shape[1]); index.add(V.astype('float32'))  # inner product = cosine for unit vectors
            self.faiss = index                                     # dense search is ready
        except Exception as e:                                     # offline or no model: dense search is unavailable
            self.enc, self.dense_error = None, str(e)[:120]        # keep the reason for the notebook

    def scores(self, query, method):
        """Similarity of the query to every chunk (higher is better)."""
        if method == 'tfidf': return (self.X @ self.tfidf.transform([query]).T).toarray().ravel()  # cosine of TF-IDF vectors
        if method == 'hybrid': return (_mm(self.scores(query, 'tfidf')) + _mm(self.scores(query, 'dense'))) / 2  # average of both
        if self.faiss is None: raise RuntimeError('dense index unavailable (needs the e5 model download)')
        q = self.enc.encode(['query: ' + query], normalize_embeddings=True).astype('float32')  # e5 expects "query: "
        d, idx = self.faiss.search(q, len(self.df))                # every chunk ranked by cosine
        dense = np.zeros(len(self.df)); dense[idx[0]] = d[0]       # put scores back in chunk order
        return dense

    def retrieve(self, query, k=5, method='hybrid', allow_confidential=True):
        """Top-k chunks for the query; confidential chunks are removed for users without rights."""
        s = self.scores(query, method)                             # score every chunk
        if not allow_confidential: s = np.where(self.df.confidential.values, -np.inf, s)  # hide confidential chunks completely
        return [dict(self.df.iloc[i], score=float(s[i])) for i in np.argsort(-s)[:k] if np.isfinite(s[i])]  # best k with scores


def get_index(dense=True):
    """Build the default index once and reuse it; the dense part is added the first time it is needed."""
    global _INDEX
    if _INDEX is None: _INDEX = Index(read_jsonl(os.path.join(DATA, 'chunks.jsonl')), dense=False)  # load every chunk
    if dense and _INDEX.faiss is None: _INDEX._build_dense()       # also after an earlier TF-IDF-only call
    return _INDEX


def retrieve(query, k=5, method='hybrid', allow_confidential=True):
    """S5 interface: top-k chunks for a query using tfidf, dense or hybrid scoring."""
    return get_index(dense=method != 'tfidf').retrieve(query, k, method, allow_confidential)  # TF-IDF alone needs no model


def recall_at_k(index, questions, quotes, ks=(1, 3, 5), method='tfidf'):
    """E1: share of questions whose quote appears in at least one of the top-k chunks."""
    found = [[norm_text(quote) in norm_text(c['text']) for c in index.retrieve(q, max(ks), method)]  # does each chunk hold the quote?
             for q, quote in zip(questions, quotes)]               # one row per question
    return {k: sum(any(f[:k]) for f in found) / len(questions) for k in ks}  # share with a hit in the first k
