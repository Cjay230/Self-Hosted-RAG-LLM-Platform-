# What it does: classifies a query so easy ones go to the small 3B model and the rest to the 7B.
# What goes in: the user's query as text.
# What comes out: the query type and the Ollama model name to use.
"""S10: query router. Logistic regression on TF-IDF features; easy questions go to the 3B model."""
import os, pickle                                                  # paths and saving the trained model
from sklearn.pipeline import make_pipeline, FeatureUnion           # chain steps, combine feature sets
from sklearn.preprocessing import StandardScaler                   # standardize features (gradient descent converges better)
from sklearn.feature_extraction.text import TfidfVectorizer        # query features
from sklearn.linear_model import LogisticRegression                # the router model
from src.common import ROOT, norm_text                             # project root and normalization

PATH = os.path.join(ROOT, 'models_small', 'router.pkl')            # trained router (small, safe to commit)
EASY = {'general', 'translation'}                                  # query types the 3B model handles well
_R = None                                                          # cached router


def make_router(penalty='l2', C=1.0):
    """TF-IDF (word + character n-grams) -> standardized -> logistic regression (saga = gradient-based solver)."""
    feats = FeatureUnion([('w', TfidfVectorizer(preprocessor=norm_text, ngram_range=(1, 2))),  # words and pairs
                          ('c', TfidfVectorizer(preprocessor=norm_text, analyzer='char_wb', ngram_range=(2, 4)))])  # character pieces work across languages
    return make_pipeline(feats, StandardScaler(with_mean=False),   # sparse-safe scaling (no centering)
                         LogisticRegression(penalty=penalty, C=C, solver='saga', max_iter=5000))  # L1 or L2 regularization


def save(model):
    """Store the trained router for the app."""
    os.makedirs(os.path.dirname(PATH), exist_ok=True)              # create models_small/
    with open(PATH, 'wb') as f: pickle.dump(model, f)              # write the pickle


def route(query):
    """Return (query type, Ollama model tag): easy types go to qwen2.5:3b, the rest to qwen2.5:7b."""
    global _R
    if _R is None:
        with open(PATH, 'rb') as f: _R = pickle.load(f)            # load once
    kind = _R.predict([query])[0]                                  # predicted query type
    return kind, 'qwen2.5:3b' if kind in EASY else 'qwen2.5:7b'    # chosen model
