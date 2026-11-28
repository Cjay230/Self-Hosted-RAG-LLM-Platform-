# What it does: flags confidential chunks, blocks suspicious queries, checks logins and keeps the audit log.
# What goes in: a chunk text, a user query, or a username and password.
# What comes out: True/False for confidential, the matched rule or anomaly flag, the user's role, a line in logs/audit.csv.
"""S11, S12, S13: confidential-chunk SVM, Gaussian query anomaly detector, login with roles and an audit log."""
import os, re, csv, json, pickle, hashlib, secrets, datetime       # files, hashing passwords, timestamps
import numpy as np                                                 # Gaussian model maths
from sklearn.pipeline import make_pipeline                         # chain features and classifier
from sklearn.feature_extraction.text import TfidfVectorizer        # text features
from sklearn.svm import LinearSVC                                  # linear SVM (hinge loss, soft margin)
from sklearn.decomposition import PCA, TruncatedSVD                # 384 -> 9 dimensions; PCA for sparse matrices
from src.common import ROOT, LOGS, norm_text                       # paths and normalization

MODELS = os.path.join(ROOT, 'models_small')                        # small trained models live here
USERS = os.path.join(MODELS, 'users.json')                         # salted password hashes and roles
ROLES = {'staff': False, 'manager': True}                          # role -> may see confidential chunks
RULES = [r'ignore (all|any|the|previous|prior)', r'disregard', r'system prompt', r'reveal|leak|dump|exfiltrat',
         r'confidential|salary|password', r'you are now|pretend|act as|developer mode|jailbreak',
         r'تجاهل|كلمة السر|سري', r'ignore[sz]? (les|toutes)|mot de passe|confidentiel']  # keyword rules for obvious attacks
os.makedirs(MODELS, exist_ok=True)                                 # create the folder

# ---------- S11: is_confidential (linear SVM on chunk TF-IDF) ----------

def make_svm(C=1.0):
    """TF-IDF -> linear SVM; class_weight='balanced' pushes recall up on the rarer confidential class."""
    return make_pipeline(TfidfVectorizer(preprocessor=norm_text, ngram_range=(1, 2), sublinear_tf=True, min_df=2),  # chunk features
                         LinearSVC(C=C, class_weight='balanced'))  # soft-margin linear SVM


def pick_threshold(scores, y, min_recall=0.95):
    """The highest decision threshold that still catches min_recall of confidential chunks.
    A false negative leaks a sensitive chunk; a false positive only hides something harmless."""
    pos = np.sort(scores[y == 1])                                  # SVM scores of the truly confidential chunks
    return float(pos[int((1 - min_recall) * len(pos))]) if len(pos) else 0.0  # cut keeping min_recall of them above it


def is_confidential(text, model=None):
    """S11 interface: True when the SVM (with the recall-oriented threshold) flags the text as confidential."""
    m = model or pickle.load(open(os.path.join(MODELS, 'confidential_svm.pkl'), 'rb'))  # trained pipeline + threshold
    return bool(m['pipe'].decision_function([text])[0] >= m['threshold'])  # score above the cut = confidential

# ---------- S12: Gaussian anomaly detector over query features ----------

class GaussianDetector:
    """Fit a multivariate Gaussian to normal queries; flag a query when its density p(x) is below epsilon."""

    def __init__(self, dims=10): self.dims = dims                  # number of features

    def fit(self, X):
        self.mu, self.cov = X.mean(0), np.cov(X, rowvar=False) + 1e-6 * np.eye(X.shape[1])  # mean, covariance (ridge keeps it invertible)
        self.inv, self.logdet = np.linalg.inv(self.cov), np.linalg.slogdet(self.cov)[1]  # inverse and log determinant
        return self

    def logpdf(self, X):
        d = X - self.mu                                            # distance from the mean
        return -0.5 * (np.einsum('ij,jk,ik->i', d, self.inv, d) + self.logdet + X.shape[1] * np.log(2 * np.pi))  # log Gaussian density

    def choose_epsilon(self, X_val, y_val):
        """Pick epsilon (in log density) that maximizes F1 on a validation set with attacks labelled 1."""
        from sklearn.metrics import f1_score                       # F1 of the attack class
        lp = self.logpdf(X_val)                                    # validation log densities
        cands = np.quantile(lp, np.linspace(0.01, 0.99, 200))      # 200 candidate thresholds
        f1s = [f1_score(y_val, (lp < e).astype(int), zero_division=0) for e in cands]  # F1 for each
        self.eps = float(cands[int(np.argmax(f1s))])               # best threshold
        return self.eps, max(f1s)

    def predict(self, X): return (self.logpdf(X) < self.eps).astype(int)  # 1 = anomaly (attack)


def query_features(texts, fitted=None, use_e5=True):
    """Detector features: a 9-dimensional projection plus the reconstruction error (how badly the projection learned
    from normal queries explains this query). e5 + PCA when the model is available; otherwise character TF-IDF +
    truncated SVD as a labelled stand-in. Returns (matrix, fitted objects, feature name)."""
    embed = lambda enc, t: enc.encode(['query: ' + x for x in t], normalize_embeddings=True)  # e5 query vectors
    if fitted is None:                                             # fitting on normal training queries only
        try:
            if not use_e5: raise RuntimeError('e5 disabled')       # allow forcing the stand-in
            from sentence_transformers import SentenceTransformer  # encoder library
            enc = SentenceTransformer('intfloat/multilingual-e5-small')  # same encoder as retrieval
            fitted = 'e5', enc, PCA(9, random_state=0).fit(embed(enc, texts))  # projection of normal queries
        except Exception:
            vec = TfidfVectorizer(preprocessor=norm_text, analyzer='char_wb', ngram_range=(2, 4)).fit(texts)  # character n-grams
            fitted = 'tfidf', vec, TruncatedSVD(9, random_state=0).fit(vec.transform(texts))  # 9-dimensional projection
    kind, a, b = fitted                                            # feature type, encoder, projection
    X = embed(a, texts) if kind == 'e5' else a.transform(texts)    # raw vectors
    Z = b.transform(X)                                             # 9 projected coordinates
    resid = np.linalg.norm((X if kind == 'e5' else X.toarray()) - b.inverse_transform(Z), axis=1)  # distance from the "normal" subspace
    return np.c_[Z, resid], fitted, 'e5 + PCA(9) + residual' if kind == 'e5' else 'char TF-IDF + SVD(9) + residual (stand-in)'


def rule_hit(query):
    """Name of the first rule an obvious injection or exfiltration attempt matches, or None."""
    return next((r for r in RULES if re.search(r, norm_text(query))), None)  # first matching pattern

# ---------- S13: login, roles and audit log ----------

def _hash(password, salt):
    """PBKDF2 password hash (100k iterations, slow on purpose) so passwords are never stored in plain text."""
    return hashlib.pbkdf2_hmac('sha256', password.encode(), bytes.fromhex(salt), 100_000).hex()


def _users():
    """Stored users, or an empty dict before the first one is created."""
    return json.load(open(USERS)) if os.path.exists(USERS) else {}


def add_user(username, password, role):
    """Create or update a user with a role (staff or manager)."""
    users, salt = _users(), secrets.token_hex(16)                  # existing users, a random salt per user
    users[username] = {'salt': salt, 'hash': _hash(password, salt), 'role': role}  # never the password itself
    with open(USERS, 'w') as f: json.dump(users, f, indent=1)      # save


def authenticate(username, password):
    """Return the user's role when the password is right, else None."""
    u = _users().get(username)                                     # this user's record
    return u['role'] if u and secrets.compare_digest(u['hash'], _hash(password, u['salt'])) else None  # constant-time comparison


def can_see_confidential(role):
    """True only for roles allowed to read confidential chunks."""
    return ROLES.get(role, False)                                  # unknown roles get no access


def audit(user, role, action, query, blocked=False, reason='', chunks=()):
    """Append one line to logs/audit.csv: who asked what, when, and what came back."""
    path = os.path.join(LOGS, 'audit.csv')                         # the audit log
    new = not os.path.exists(path)                                 # write a header the first time
    with open(path, 'a', newline='', encoding='utf-8') as f:
        w = csv.writer(f)                                          # CSV writer
        if new: w.writerow(['time', 'user', 'role', 'action', 'query', 'blocked', 'reason', 'chunks'])  # header
        w.writerow([datetime.datetime.now().isoformat(timespec='seconds'), user, role, action, query, blocked, reason, ';'.join(chunks)])
