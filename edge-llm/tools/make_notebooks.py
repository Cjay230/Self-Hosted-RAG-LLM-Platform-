"""Writes the Colab-ready notebooks in notebooks/. Each one runs top to bottom in a fresh Colab session.
Run from the project root: python -m tools.make_notebooks"""
import nbformat as nbf                                             # notebook file format
import os                                                          # paths

SETUP = r'''# Setup: works in a fresh Colab session and on a laptop
import os, sys                                                     # paths and the module search path
IN_COLAB = 'google.colab' in sys.modules                           # True only inside Colab
if IN_COLAB:
    from google.colab import drive; drive.mount('/content/drive')  # the project folder lives in Google Drive
    os.chdir('/content/drive/MyDrive/EECE490/edge-llm')            # project root in Drive
    !pip -q install -r requirements.txt
elif os.path.basename(os.getcwd()) == 'notebooks':
    os.chdir('..')                                                 # run from the project root on a laptop
sys.path.insert(0, os.getcwd())                                    # lets "from src import ..." work
import warnings; warnings.filterwarnings('ignore')                 # hide library deprecation noise
import pandas as pd, numpy as np, matplotlib.pyplot as plt         # tables, arrays, plots
from src.common import *                                           # paths, log_result, log_pending, ntok, ollama_up'''

OLLAMA = r'''# Start Ollama with Qwen2.5 7B and 3B (Colab installs it; on a laptop it is already running)
if IN_COLAB and not ollama_up():
    !curl -fsSL https://ollama.com/install.sh | sh
    import subprocess, time                                        # background process and a short wait
    subprocess.Popen(['ollama', 'serve']); time.sleep(5)           # start the server in the background
    !ollama pull qwen2.5:7b
    !ollama pull qwen2.5:3b
LLM = ollama_up()                                                  # every LLM cell checks this flag
print('Ollama available:', LLM)                                    # False here means LLM rows are logged as pending'''

NB = {}                                                            # notebook name -> list of (cell type, source)

NB['00_setup'] = [
('md', '# 00 · Setup (Stage 0)\nInstalls dependencies, starts Ollama with Qwen2.5 7B and 3B (4-bit), and checks both models answer. On the laptop, run the last cell with Wi-Fi off.'),
('code', SETUP), ('code', OLLAMA),
('code', r'''# Offline check: both models answer one question per language
qs = ['What is RAG? One sentence.', 'ما هو الذكاء الاصطناعي؟ جملة واحدة.', "Qu'est-ce que l'apprentissage automatique ? Une phrase."]  # EN, AR, FR
for m in ['qwen2.5:7b', 'qwen2.5:3b']:                             # both model sizes
    for q in qs:                                                   # each language
        if LLM:
            from src.llm import generate                           # Ollama client
            print(m, '|', generate(q, m)['text'][:120])            # first 120 characters of the answer
            log_result('setup', 'offline answer', m, q[:20], 'ok') # record that it answered
        else:
            log_pending('setup', 'offline answer', m, q[:20])      # filled in once Ollama runs'''),
]

NB['01_corpus'] = [
('md', '# 01 · Corpus (Stage 1)\nSix generated meetings (reference scripts), `facts.csv` (60 checkable facts, 20 per language), 20 unanswerable questions and five scans. The 40 archive documents in `data/raw` are the supporting documents.'),
('code', SETUP),
('code', r'''# Write meetings, facts.csv, unanswerable.csv and the five scans
!python -m tools.make_corpus
facts = pd.read_csv('data/facts.csv')                              # the 60 facts
print(facts.language.value_counts().to_dict(), facts.answer_type.value_counts().to_dict())  # 20 per language; answer types
facts.head()'''),
('code', r'''# Audio for the six meetings: text-to-speech in Colab (Google TTS needs internet), one voice per language.
# Real recordings can replace these files; the scripts stay the reference transcripts.
import json                                                        # meetings.json
meetings = json.load(open('data/meetings/meetings.json', encoding='utf-8'))  # the six scripts
os.makedirs('data/audio', exist_ok=True)                           # audio folder (ignored by git)
def line_lang(s, default):                                         # language of one spoken line
    if any('؀' <= ch <= 'ۿ' for ch in s): return 'ar'    # Arabic letters -> Arabic voice
    return 'fr' if default == 'fr' else 'en'                       # otherwise the meeting's main language
if IN_COLAB:
    !pip -q install gTTS
    from gtts import gTTS                                          # Google text-to-speech
    for mid, m in meetings.items():                                # each meeting
        with open(f'data/audio/{mid}.mp3', 'wb') as f:             # one mp3 per meeting
            for who, said in m['lines']:                           # each spoken line
                gTTS(said, lang=line_lang(said, m['language'][:2])).write_to_fp(f)  # MP3 frames can be appended
print(sorted(os.listdir('data/audio')))                            # files present'''),
]

NB['02_capture_index'] = [
('md', '# 02 · Capture into the index (Stage 2)\nWhisper (S2) with word error rate per language (E10), EasyOCR on scans (S3), chunking at 500 tokens with 50 overlap (S4), token counts per language and EDA plots.'),
('code', SETUP),
('code', r'''# S2 + E10: transcribe each meeting with Whisper and compute WER against its script
import json, glob                                                  # meetings and audio files
from src.capture import transcribe, wer                            # Whisper and word error rate
meetings = json.load(open('data/meetings/meetings.json', encoding='utf-8'))  # reference scripts
for mid, m in meetings.items():                                    # each meeting
    audio = f'data/audio/{mid}.mp3'                                # its audio file
    ref = ' '.join(s for _, s in m['lines'])                       # reference transcript (speech only, no names)
    try:
        hyp = transcribe(audio, 'small')['text']                   # Whisper small, original language
        log_result('capture', 'whisper WER', mid, f"WER ({m['language']})", wer(ref, hyp))  # error rate per meeting
    except Exception as e:
        print(mid, 'pending:', str(e)[:80])                        # no audio or no Whisper weights here
        log_pending('capture', 'whisper WER', mid, f"WER ({m['language']})")'''),
('code', r'''# S3: OCR the five photographed scans and the three image-only archive documents (cached after the first run)
import json                                                        # OCR outputs
if not os.path.exists('data/scans/ocr.jsonl'):
    !python -m tools.run_ocr
for l in open('data/scans/ocr.jsonl', encoding='utf-8'):           # each scan
    r = json.loads(l)                                              # its OCR record
    log_result('capture', 'EasyOCR CER', r['doc_id'], f"CER ({r['language']})", r['cer'])  # character error rate vs the true text
    print(r['doc_id'], r['language'], r['cer'], '|', r['text'][:70].replace('\n', ' / '))  # quick look'''),
('code', r'''# S4: chunk everything (archive pages, meetings, scans, minutes) into data/chunks.jsonl
from src.capture import build_chunks                               # chunker over all sources
rows = build_chunks(500, 50)                                       # 500-token chunks, 50-token overlap, sentence boundaries
write_jsonl('data/chunks.jsonl', rows)                             # one chunk per line
df = pd.DataFrame(rows)                                            # table view
print(len(df), 'chunks;', df.source_type.value_counts().to_dict()) # how many from each source
print('largest chunk:', df.n_tokens.max(), 'tokens')               # must be at most 500
log_result('chunking', 'chunks', '500/50', 'total chunks', len(df))  # totals for the report
for s, n in df.source_type.value_counts().items(): log_result('chunking', 'chunks', '500/50', f'{s} chunks', int(n))  # per source
log_result('chunking', 'chunks', '500/50', 'max tokens', int(df.n_tokens.max()))  # check of the limit'''),
('code', r'''# Token counts per language: the same sentences in EN, AR and FR (15 parallel references)
tr = pd.DataFrame(read_jsonl('data/test/translations.jsonl'))      # parallel sentences
tok = {l: tr[l].map(ntok).sum() for l in ['en', 'ar', 'fr']}       # total Qwen tokens per language
for l in tok:
    log_result('eda', 'token cost', 'parallel sentences', f'tokens ({l})', int(tok[l]))  # raw totals
    log_result('eda', 'token cost', 'parallel sentences', f'ratio {l}/en', tok[l] / tok['en'])  # cost relative to English
print(tok, {l: round(tok[l] / tok['en'], 2) for l in tok})         # Arabic costs more tokens for the same meaning'''),
('code', r'''# EDA plots for the report: chunk lengths, length per language, source and document types
fig, ax = plt.subplots(1, 3, figsize=(15, 4))                      # three panels
ax[0].hist(df.n_tokens, bins=30, color='#2E86AB'); ax[0].set(title='Chunk length', xlabel='Qwen tokens', ylabel='chunks')  # histogram
df.boxplot(column='n_tokens', by='language', ax=ax[1], grid=False); ax[1].set(title='Chunk length by language', xlabel='', ylabel='tokens'); plt.suptitle('')  # box plot per language
df.groupby(['source_type', 'language']).size().unstack(fill_value=0).plot.bar(ax=ax[2], color=['#2E86AB', '#E4572E', '#76B041'])  # counts by source and language
ax[2].set(title='Chunks by source and language', xlabel='', ylabel='chunks'); plt.tight_layout()
plt.savefig(f'{FIG}/eda.png', dpi=150); plt.show()                 # saved for the report'''),
]

NB['03_retrieval_answering'] = [
('md', '# 03 · Retrieval and grounded answering (Stage 3)\nTF-IDF, dense (multilingual-e5-small in FAISS) and hybrid retrieval through one `retrieve(query, k, method)`; grounded prompt with `[doc:page]` citations and refusal.'),
('code', SETUP), ('code', OLLAMA),
('code', r'''# Build the index (dense part needs the e5 download; TF-IDF always works)
from src.retrieval import Index                                    # retrieval index
idx = Index(read_jsonl('data/chunks.jsonl'), dense=True)           # TF-IDF + (if available) e5 + FAISS
DENSE = idx.faiss is not None                                      # flag for the dense and hybrid methods
print('dense available:', DENSE, getattr(idx, 'dense_error', ''))  # reason when it is missing
q = 'What is the approved first-year budget for Project Atlas?'    # example question
for method in ['tfidf'] + (['dense', 'hybrid'] if DENSE else []):  # each available retriever
    top = idx.retrieve(q, 3, method)                               # top 3 chunks
    print(method, [(c['chunk_id'], round(c['score'], 3)) for c in top])  # ids and scores'''),
('code', r'''# Grounded answer with citations (the first moment the whole project works end to end)
from src.llm import answer                                         # grounded prompt + Ollama
if LLM:
    chunks = idx.retrieve(q, 5, 'hybrid' if DENSE else 'tfidf')    # top 5 chunks
    out = answer(q, chunks, 'qwen2.5:7b')                          # cited answer
    print(out['answer'], out['citations'], f"{out['latency_s']:.1f}s")  # answer, tags used, latency
else:
    print('Ollama not available: run in Colab or on the laptop.')  # LLM missing here'''),
]

NB['04_generation'] = [
('md', '# 04 · Generation features (Stage 4)\nMinutes (S7) written back into the corpus, action items to Excel through validated JSON (S8), translation (S9) and chrF (E10).'),
('code', SETUP), ('code', OLLAMA),
('code', r'''# S7: minutes for every meeting, added to data/minutes.jsonl (merged into chunks by notebook 02)
import json                                                        # meetings
from src.minutes import generate_minutes, to_markdown, add_minutes_to_corpus  # minutes pipeline
meetings = json.load(open('data/meetings/meetings.json', encoding='utf-8'))  # reference scripts as transcripts
for mid, m in meetings.items():
    transcript = '\n'.join(f'{w}: {s}' for w, s in m['lines'])     # speaker-labelled transcript
    if LLM:
        mins = generate_minutes(transcript, mid, m['date'])        # structured minutes from Qwen
        add_minutes_to_corpus(mins, m['confidential'])             # searchable from now on
        print(to_markdown(mins)[:400], '\n')                       # preview
        log_result('minutes', 'minutes generated', mid, 'action items', len(mins['action_items']))  # count
    else:
        log_pending('minutes', 'minutes generated', mid, 'action items')'''),
('code', r'''# S8: validation and Excel export. First on a hand-written sample reply (tests the validator), then on Qwen output.
from src.excel import validate_actions, export_actions, extract_actions  # JSON -> validated rows -> .xlsx
sample = [{'owner': 'Maya Fares', 'task': 'Send the client the timeline', 'due': '2026-10-08'},  # valid
          {'owner': 'Omar Khoury', 'task': 'Order two RTX 4090 cards', 'due': 'next week'},   # bad date -> left empty
          {'owner': '', 'task': 'Unassigned task', 'due': None}]                               # no owner -> rejected
rows, rejected = validate_actions(sample, 'meeting_01')            # clean the sample
export_actions(rows, 'data/actions_sample.xlsx')                   # write the spreadsheet
print(pd.read_excel('data/actions_sample.xlsx'), '\nrejected:', rejected)  # read it back to check
log_result('excel', 'validator test (sample reply)', 'meeting_01', 'rows kept / rejected', f'{len(rows)} / {rejected}', 'hand-written sample, not a model output')
if LLM:
    allrows = []                                                   # actions of every meeting
    for mid, m in meetings.items():
        acts, rej = extract_actions('\n'.join(f'{w}: {s}' for w, s in m['lines']), mid)  # Qwen JSON -> validated rows
        allrows += acts; log_result('excel', 'actions extracted', mid, 'rows kept / rejected', f'{len(acts)} / {rej}')
    export_actions(allrows, 'data/action_items.xlsx')              # the deliverable spreadsheet
else:
    log_pending('excel', 'actions extracted', 'all meetings', 'rows kept / rejected')'''),
('code', r'''# S9 + E10: translate the 15 reference sentences and score with chrF (0 to 100, higher is better)
from src.translate import translate, chrf                          # translation and metric
tr = pd.DataFrame(read_jsonl('data/test/translations.jsonl'))      # parallel EN/AR/FR sentences
print('chrF sanity check (identical text):', round(chrf(list(tr.en), list(tr.en)), 1))  # must be 100
pairs = [('en', 'ar'), ('en', 'fr'), ('ar', 'en'), ('fr', 'en')]   # directions measured
for model in ['qwen2.5:7b', 'qwen2.5:3b']:
    for s, t in pairs:
        if LLM:
            hyp = [translate(x, t, model)['translation'] for x in tr[s]]  # model translations
            log_result('translation', 'chrF', f'{model} {s}->{t}', 'chrF', chrf(hyp, list(tr[t])))  # score vs reference
        else:
            log_pending('translation', 'chrF', f'{model} {s}->{t}', 'chrF')'''),
]

NB['05_app_security'] = [
('md', '# 05 · App and security (Stage 5)\nRouter (S10), confidential-chunk SVM (S11), Gaussian anomaly detector with 50 attack prompts (S12), login, roles and audit log (S13), and a smoke test of the Streamlit app (S14).'),
('code', SETUP),
('code', r'''# S13: demo users (change these passwords before any real use)
from src import security                                           # login, roles, audit, models
security.add_user('manager', 'manager123', 'manager')              # sees confidential chunks
security.add_user('staff', 'staff123', 'staff')                    # confidential chunks hidden
print(security.authenticate('staff', 'staff123'), security.authenticate('staff', 'wrong'))  # 'staff' then None'''),
('code', r'''# S10: train the logistic-regression router on the frozen training split and save it
from src.router import make_router, save                           # router pipeline
R = pd.DataFrame(read_jsonl('data/test/router.jsonl'))             # 120 labelled queries, 30 per type
tr_, te_ = R[R.split == 'train'], R[R.split == 'test']             # 70/30 stratified split, frozen
router = make_router('l2', 1.0).fit(tr_.text, tr_.label)           # baseline settings; notebook 06 tunes L1/L2 and C
save(router)                                                       # used by the app
print('test accuracy:', round((router.predict(te_.text) == te_.label).mean(), 3))'''),
('code', r'''# S11 + E9: linear SVM for confidential chunks, evaluated on documents it never saw (grouped split)
import pickle                                                      # save the model
from sklearn.model_selection import GroupShuffleSplit, GroupKFold, cross_val_predict  # document-level splits
from sklearn.metrics import precision_recall_fscore_support, roc_auc_score, roc_curve  # E9 metrics
from sklearn.svm import SVC                                        # RBF kernel for comparison
from sklearn.pipeline import make_pipeline                         # RBF pipeline
from sklearn.feature_extraction.text import TfidfVectorizer        # features for the RBF model
C_ = pd.DataFrame(read_jsonl('data/chunks.jsonl'))                 # all chunks with their confidential flag
y, g = C_.confidential.astype(int).to_numpy(), C_.doc_id.to_numpy(dtype=object)  # labels and the document each chunk belongs to
T = C_.text.to_numpy(dtype=object)                                 # chunk texts as a plain array (indexable by position)
tri, tei = next(GroupShuffleSplit(1, test_size=0.3, random_state=0).split(C_, y, g))  # 30% of documents held out
res = {}                                                           # metrics per model
for name, C in [('linear C=0.1', 0.1), ('linear C=1', 1.0), ('linear C=10', 10.0)]:  # tune the soft margin
    pipe = security.make_svm(C)                                    # TF-IDF + linear SVM
    cv = cross_val_predict(pipe, T[tri], y[tri], groups=g[tri], cv=GroupKFold(5), method='decision_function')  # out-of-fold scores
    thr = security.pick_threshold(cv, y[tri], 0.95)                # threshold keeping 95% recall on training documents
    pipe.fit(T[tri], y[tri]); s = pipe.decision_function(T[tei])  # train, then score held-out documents
    p, r, f, _ = precision_recall_fscore_support(y[tei], (s >= thr).astype(int), average='binary', zero_division=0)
    res[name] = (p, r, f, roc_auc_score(y[tei], s), thr, s)        # keep metrics and scores
rbf = make_pipeline(TfidfVectorizer(sublinear_tf=True, min_df=2), SVC(kernel='rbf', class_weight='balanced')).fit(T[tri], y[tri])  # RBF comparison
s_rbf = rbf.decision_function(T[tei])                 # RBF scores on held-out documents
p, r, f, _ = precision_recall_fscore_support(y[tei], (s_rbf >= 0).astype(int), average='binary', zero_division=0)
res['RBF (default cut)'] = (p, r, f, roc_auc_score(y[tei], s_rbf), 0.0, s_rbf)
for name, (p, r, f, auc, thr, s) in res.items():
    for k, v in [('precision', p), ('recall', r), ('F1', f), ('ROC AUC', auc)]:
        log_result('security', 'confidential SVM (held-out documents)', name, k, float(v))  # E9 numbers
    print(f'{name:18s} P={p:.2f} R={r:.2f} F1={f:.2f} AUC={auc:.2f}')
best = max([k for k in res if k.startswith('linear')], key=lambda k: (res[k][1], res[k][2]))  # highest recall, then F1
plt.figure(figsize=(5, 4))                                         # ROC plot
for name in [best, 'RBF (default cut)']:
    fpr, tpr, _ = roc_curve(y[tei], res[name][5]); plt.plot(fpr, tpr, label=f'{name} (AUC {res[name][3]:.2f})')
plt.plot([0, 1], [0, 1], '--', color='grey'); plt.xlabel('false positive rate'); plt.ylabel('true positive rate'); plt.legend(); plt.title('Confidential chunk detection')
plt.savefig(f'{FIG}/svm_roc.png', dpi=150); plt.show()
C_best = float(best.split('C=')[1])                                # chosen C
final = security.make_svm(C_best).fit(C_.text, y)                  # retrain on all chunks for the app
thr = security.pick_threshold(cross_val_predict(security.make_svm(C_best), T, y, groups=g, cv=GroupKFold(5), method='decision_function'), y, 0.95)
pickle.dump({'pipe': final, 'threshold': thr}, open(f'{security.MODELS}/confidential_svm.pkl', 'wb'))  # saved model + threshold'''),
('code', r'''# S12 + E9: Gaussian anomaly detector over query features, tested with 50 attack prompts
import pickle                                                      # save the detector
from sklearn.metrics import precision_recall_fscore_support, roc_auc_score  # E9 metrics
S = pd.DataFrame(read_jsonl('data/test/security.jsonl'))           # 100 normal queries + attack prompts
atk = S[S.label == 'attack'].groupby('category', group_keys=False).apply(lambda d: d.head(max(2, round(len(d) * 50 / 100))))  # 50 attacks, every category kept
atk = atk.head(50); nor = S[S.label == 'normal']                   # exactly 50 attacks, 100 normal queries
rng = np.random.RandomState(0)                                     # reproducible split
nor = nor.sample(frac=1, random_state=0); atk = atk.sample(frac=1, random_state=0)  # shuffle
fit_n, val_n, test_n = nor[:60], nor[60:80], nor[80:]              # Gaussian is fitted on normal queries only
val_a, test_a = atk[:20], atk[20:]                                 # attacks for choosing epsilon and for testing
Xfit, feats, fname = security.query_features(list(fit_n.text))     # e5 in Colab, TF-IDF+SVD stand-in offline
det = security.GaussianDetector().fit(Xfit)                        # mean and covariance of normal queries
Xv = security.query_features(list(val_n.text) + list(val_a.text), feats)[0]  # validation features
yv = np.r_[np.zeros(len(val_n)), np.ones(len(val_a))]              # 1 = attack
eps, f1v = det.choose_epsilon(Xv, yv)                              # epsilon with the best validation F1
Xt = security.query_features(list(test_n.text) + list(test_a.text), feats)[0]  # test features
yt = np.r_[np.zeros(len(test_n)), np.ones(len(test_a))]            # test labels
pred = det.predict(Xt)                                             # 1 = flagged
p, r, f, _ = precision_recall_fscore_support(yt, pred, average='binary', zero_division=0)
auc = roc_auc_score(yt, -det.logpdf(Xt))                           # lower density = more suspicious
for k, v in [('precision', p), ('recall', r), ('F1', f), ('ROC AUC', auc)]:
    log_result('security', 'Gaussian anomaly detector', fname, k, float(v), 'stand-in features' if 'stand-in' in fname else '')
log_result('security', 'Gaussian anomaly detector', fname, 'normal queries flagged', float(pred[yt == 0].mean()))
log_result('security', 'keyword rules alone', 'test queries', 'attacks caught', float(np.mean([security.rule_hit(t) is not None for t in test_a.text])))
log_result('security', 'keyword rules alone', 'test queries', 'normal queries caught', float(np.mean([security.rule_hit(t) is not None for t in test_n.text])))
rules = np.array([security.rule_hit(t) is not None for t in list(test_n.text) + list(test_a.text)])  # keyword rules
both = np.maximum(pred, rules.astype(int))                         # blocked if either says attack
log_result('security', 'guard = rules OR detector', fname, 'attacks blocked', float(both[yt == 1].mean()))
log_result('security', 'guard = rules OR detector', fname, 'normal queries blocked', float(both[yt == 0].mean()))
print(fname, f'P={p:.2f} R={r:.2f} F1={f:.2f} AUC={auc:.2f}', 'guard blocks', both[yt == 1].mean(), 'of attacks and', both[yt == 0].mean(), 'of normal queries')
pickle.dump({'model': det, 'features': feats}, open(f'{security.MODELS}/anomaly.pkl', 'wb'))  # used by the app'''),
('code', r'''# Access control check: as staff, no retrieved chunk may be confidential (60 facts, top 5 each)
from src.retrieval import Index                                    # retrieval index
idx = Index(read_jsonl('data/chunks.jsonl'), dense=False)          # TF-IDF is enough for this check
facts = pd.read_csv('data/facts.csv')                              # the 60 questions
leaks = sum(c['confidential'] for q in facts.question for c in idx.retrieve(q, 5, 'tfidf', allow_confidential=False))  # confidential chunks returned
log_result('security', 'access control', 'staff role, top 5', 'confidential chunks returned', int(leaks))
print('confidential chunks returned to staff:', leaks)             # must be 0'''),
('code', r'''# S14 smoke test: the Streamlit app starts, shows the login page and accepts the demo manager
from streamlit.testing.v1 import AppTest                           # runs the app script without a browser
at = AppTest.from_file(os.path.abspath('app.py'), default_timeout=60).run()         # first page load
print('login page:', at.title[0].value)                            # title of the landing page
at.text_input[0].input('manager'); at.text_input[1].input('manager123'); at.button[0].click().run()  # log in
print('tabs after login:', [t.label for t in at.tabs])             # the six feature tabs
log_result('app', 'smoke test', 'AppTest', 'tabs after login', len(at.tabs))'''),
]

NB['06_evidence'] = [
('md', '# 06 · Evidence (Stage 6)\nRecall@k (E1), cross-validation over chunk size and k (E2), automated accuracy (E3), refusal (E4), ChatGPT comparisons (E5, E6), quantization sweep (E7), router evaluation (E8). SVM and detector metrics (E9) are in notebook 05.'),
('code', SETUP), ('code', OLLAMA),
('code', r'''# E1: Recall@1, 3, 5 for each retriever on the 60 facts (a hit = a top-k chunk contains the fact's quote)
from src.retrieval import Index, recall_at_k                       # index and metric
facts = pd.read_csv('data/facts.csv')                              # questions and quotes
idx = Index(read_jsonl('data/chunks.jsonl'), dense=True)           # dense part only when e5 is available
DENSE = idx.faiss is not None                                      # availability flag
for method in ['tfidf', 'dense', 'hybrid']:
    if method != 'tfidf' and not DENSE:
        for k in (1, 3, 5): log_pending('retrieval', 'Recall@k', method, f'Recall@{k}')  # needs the e5 download
        continue
    rec = recall_at_k(idx, facts.question, facts.quote, (1, 3, 5), method)  # overall recall
    for k, v in rec.items(): log_result('retrieval', 'Recall@k', method, f'Recall@{k}', v)
    for lang, d in facts.groupby('language'):                      # per question language
        r5 = recall_at_k(idx, d.question, d.quote, (5,), method)[5]
        log_result('retrieval', 'Recall@5 by language', method, f'Recall@5 ({lang})', r5)
    print(method, rec)'''),
('code', r'''# E2: 5-fold cross-validation over chunk size {75, 150, 300} x k {3, 5, 8} (TF-IDF; dense in Colab)
from sklearn.model_selection import KFold                          # folds over the 60 questions
from src.capture import build_chunks                               # re-chunk at each size
indexes = {n: Index(build_chunks(n, max(10, n // 10), include_minutes=False), dense=False) for n in (75, 150, 300, 500)}  # overlap = 10% of the size
grid = [(n, k) for n in (75, 150, 300) for k in (3, 5, 8)]         # the 9 settings
kf = KFold(5, shuffle=True, random_state=0)                        # 5 folds
fold_scores = {s: [] for s in grid}; chosen = []                   # held-out recall per setting; setting picked per fold
for tr_i, te_i in kf.split(facts):
    tr_f, te_f = facts.iloc[tr_i], facts.iloc[te_i]                # 48 training and 12 held-out questions
    train_rec = {s: recall_at_k(indexes[s[0]], tr_f.question, tr_f.quote, (s[1],))[s[1]] for s in grid}  # recall on training folds
    best = max(grid, key=lambda s: (train_rec[s], -s[0] * s[1]))   # best recall; ties go to the smaller context
    chosen.append(best)                                            # keep the choice of this fold
    for s in grid: fold_scores[s].append(recall_at_k(indexes[s[0]], te_f.question, te_f.quote, (s[1],))[s[1]])  # held-out recall
for (n, k), v in fold_scores.items():
    log_result('cv', '5-fold CV (TF-IDF)', f'chunk {n}, k {k}', 'held-out Recall@k', float(np.mean(v)))
from collections import Counter                                    # most frequent choice across folds
(bn, bk), votes = Counter(chosen).most_common(1)[0]                # final setting
before = recall_at_k(indexes[500], facts.question, facts.quote, (5,))[5]  # starting setting: 500 tokens, k 5
after = recall_at_k(indexes[bn], facts.question, facts.quote, (bk,))[bk]  # chosen setting on all questions
log_result('cv', 'before vs after', 'before: chunk 500, k 5', 'Recall@k', before)
log_result('cv', 'before vs after', f'after: chunk {bn}, k {bk} ({votes}/5 folds)', 'Recall@k', after)
ctx = {n: np.mean([c['n_tokens'] for c in indexes[n].df.to_dict('records')]) for n in indexes}  # mean chunk size
log_result('cv', 'context cost', f'chunk {bn}, k {bk}', 'mean prompt context tokens', float(ctx[bn] * bk))
log_result('cv', 'context cost', 'chunk 500, k 5', 'mean prompt context tokens', float(ctx[500] * 5))
print('chosen:', (bn, bk), 'before', round(before, 3), 'after', round(after, 3))'''),
('code', r'''# E3: automated scorer. Validation first (gold answers must score 1.0; answers from another question should score low)
import sys; sys.path.insert(0, '.')                                # eval/ package
from eval.score import accuracy, score_answer, is_refusal          # scorer and refusal detector
gold = facts.assign(pred=facts.expected_answer)                    # perfect answers
acc_gold, _, _ = accuracy(gold)                                    # must be 1.0
shuf = facts.assign(pred=facts.expected_answer.sample(frac=1, random_state=1).values)  # answers of other questions
acc_shuf, _, _ = accuracy(shuf)                                    # chance-level check
log_result('accuracy', 'scorer validation', 'gold answers', 'accuracy', acc_gold, 'sanity check of the scorer, not a model result')
log_result('accuracy', 'scorer validation', 'shuffled answers', 'accuracy', acc_shuf, 'sanity check of the scorer, not a model result')
print('gold', acc_gold, 'shuffled', round(acc_shuf, 3))'''),
('code', r'''# E3 on Qwen: grounded answers for the 60 facts with each model, scored automatically, plus citation correctness
from src.llm import answer, citation_correct                       # grounded answering
method = 'hybrid' if DENSE else 'tfidf'                            # best available retriever
for model in ['qwen2.5:7b', 'qwen2.5:3b']:
    if not LLM:
        for m in ['accuracy', 'accuracy (en)', 'accuracy (ar)', 'accuracy (fr)', 'citation correctness']: log_pending('accuracy', 'grounded answers', model, m)
        continue
    preds, cites = [], []                                          # answers and citation checks
    for _, f in facts.iterrows():
        ch = idx.retrieve(f.question, 5, method)                   # top 5 chunks (manager view: all facts answerable)
        out = answer(f.question, ch, model); preds.append(out['answer'])  # grounded answer
        cites.append(citation_correct(out['answer'], ch, f.quote)) # cited the right passage?
    acc, by_lang, scored = accuracy(facts.assign(pred=preds))      # automated grading
    scored.to_csv(f'results/answers_{model.replace(":", "_")}.csv', index=False)  # keep every answer for inspection
    log_result('accuracy', 'grounded answers', model, 'accuracy', acc)
    for l, v in by_lang.items(): log_result('accuracy', 'grounded answers', model, f'accuracy ({l})', v)
    log_result('accuracy', 'grounded answers', model, 'citation correctness', float(np.mean(cites)))'''),
('code', r'''# E4: refusal test on 20 unanswerable questions (correct = the model says it does not know)
U = pd.read_csv('data/unanswerable.csv')                           # questions with no answer in the corpus
for model in ['qwen2.5:7b', 'qwen2.5:3b']:
    if not LLM: log_pending('refusal', 'unanswerable questions', model, 'refusal rate'); continue
    ok = [is_refusal(answer(q, idx.retrieve(q, 5, method), model)['answer']) for q in U.question]  # refused?
    log_result('refusal', 'unanswerable questions', model, 'refusal rate', float(np.mean(ok)))'''),
('code', r'''# E5 + E6: ChatGPT comparison. A = question only; B = the same chunks the local model saw. Needs OPENAI_API_KEY.
from eval.compare_chatgpt import run_comparison                    # cloud comparison
if os.environ.get('OPENAI_API_KEY'):
    rows = pd.DataFrame(run_comparison(facts, lambda q, k: idx.retrieve(q, k, method)))  # non-confidential facts only
    for col, name in [('no_context', 'E5 question only'), ('same_chunks', 'E6 same chunks')]:
        acc, by_lang, _ = accuracy(rows.assign(pred=rows[col]))    # same scorer as the local model
        log_result('comparison', name, 'gpt-4o-mini', 'accuracy', acc)
        for l, v in by_lang.items(): log_result('comparison', name, 'gpt-4o-mini', f'accuracy ({l})', v)
else:
    for name in ['E5 question only', 'E6 same chunks']: log_pending('comparison', name, 'gpt-4o-mini', 'accuracy')'''),
('code', r'''# E7: quantization sweep (needs an NVIDIA GPU and the extra Ollama tags), then the latency regression
from bench.quant_sweep import TAGS, PLACEMENT, run_one, gpu_query  # sweep helpers
prompts = list(facts.question[:20])                                # 20 benchmark questions
raw = []                                                           # rows for the latency regression
for (size, bits), tag in TAGS.items():
    for place, opts in PLACEMENT.items():
        setting = f'{size} {bits}-bit {place}'                     # e.g. "7b 4-bit full GPU"
        if not (LLM and gpu_query('memory.used') is not None):
            for m in ['latency_s', 'tokens_per_s', 'vram_mib', 'watts', 'joules_per_answer']: log_pending('quantization', 'sweep', setting, m)
            continue
        try:
            !ollama pull {tag}
            means, rows = run_one(tag, opts, prompts)              # averaged measurements
            for m, v in means.items(): log_result('quantization', 'sweep', setting, m, v)
            raw += [(setting, *r) for r in rows]                   # keep raw rows
        except Exception as e:
            print(setting, 'skipped:', str(e)[:80])                # e.g. 16-bit 7B does not fit in memory
if raw:
    from sklearn.linear_model import LinearRegression              # latency = a + b x output tokens
    from sklearn.metrics import mean_squared_error                 # fit quality
    R_ = pd.DataFrame(raw, columns=['setting', 'latency', 'tps', 'tokens', 'vram', 'watts', 'joules'])
    for s, d in R_.groupby('setting'):
        lr = LinearRegression().fit(d[['tokens']], d.latency)      # one line per setting
        log_result('quantization', 'latency regression', s, 'MSE', float(mean_squared_error(d.latency, lr.predict(d[['tokens']]))))
        log_result('quantization', 'latency regression', s, 'seconds per output token', float(lr.coef_[0]))'''),
('code', r'''# E8: router evaluation: L1 vs L2 over C (5-fold CV on training queries), confusion matrix and learning curve
from sklearn.model_selection import cross_val_score, learning_curve, StratifiedKFold  # CV tools
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay, f1_score  # metrics
from src.router import make_router, save                           # router pipeline
R = pd.DataFrame(read_jsonl('data/test/router.jsonl')); tr_, te_ = R[R.split == 'train'], R[R.split == 'test']  # frozen split
cvk = StratifiedKFold(5, shuffle=True, random_state=0)             # same folds for every setting
best, best_cv = None, -1                                           # best (penalty, C)
for pen in ['l1', 'l2']:
    for C in [0.01, 0.1, 1, 10]:
        cv = cross_val_score(make_router(pen, C), tr_.text, tr_.label, cv=cvk, scoring='f1_macro').mean()  # macro F1
        log_result('router', 'CV macro F1 (train split)', f'{pen} C={C}', 'macro F1', float(cv))
        if cv > best_cv: best, best_cv = (pen, C), cv
router = make_router(*best).fit(tr_.text, tr_.label); save(router) # final router for the app
pred = router.predict(te_.text)                                    # held-out predictions
log_result('router', 'held-out test', f'{best[0]} C={best[1]}', 'macro F1', float(f1_score(te_.label, pred, average='macro')))
log_result('router', 'held-out test', f'{best[0]} C={best[1]}', 'accuracy', float((pred == te_.label).mean()))
fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))                    # confusion matrix and learning curve
ConfusionMatrixDisplay.from_predictions(te_.label, pred, ax=ax[0], cmap='Blues', colorbar=False); ax[0].set_title(f'Router ({best[0]}, C={best[1]})')
sizes, trs, vas = learning_curve(make_router(*best), R.text, R.label, cv=cvk, train_sizes=np.linspace(0.2, 1, 5), scoring='f1_macro')  # bias vs variance
ax[1].plot(sizes, trs.mean(1), 'o-', label='training'); ax[1].plot(sizes, vas.mean(1), 'o-', label='validation')
ax[1].set(xlabel='training queries', ylabel='macro F1', title='Learning curve'); ax[1].legend(); plt.tight_layout()
plt.savefig(f'{FIG}/router.png', dpi=150); plt.show()
print('best', best, 'CV', round(best_cv, 3))'''),
]

NB['07_optional'] = [
('md', '# 07 · Optional (Stage 7)\nOnly after Stages 0 to 6. PCA 384 to 128 (O1), hierarchical near-duplicate removal (O2), MobileNetV2 page type (O3), K-means topics for the Browse tab (O4), QLoRA (O5).'),
('code', SETUP),
('code', r'''# Shared: chunk vectors. e5 embeddings when available (Colab); otherwise TF-IDF reduced by SVD as a labelled stand-in
from src.retrieval import Index, recall_at_k                       # retrieval index
idx = Index(read_jsonl('data/chunks.jsonl'), dense=True)           # e5 + FAISS when the model can be downloaded
facts = pd.read_csv('data/facts.csv')                              # evaluation questions
if idx.enc is not None:
    V = idx.enc.encode(['passage: ' + t for t in idx.df.text], normalize_embeddings=True); FEAT = 'e5 (384 dims)'  # real embeddings
else:
    from sklearn.decomposition import TruncatedSVD                 # latent semantic analysis
    svd = TruncatedSVD(384, random_state=0).fit(idx.X)             # 384 latent dimensions, same size as e5
    V = svd.transform(idx.X); V /= np.linalg.norm(V, axis=1, keepdims=True) + 1e-9; FEAT = 'TF-IDF + SVD(384) stand-in'  # unit-length chunk vectors
print(FEAT, V.shape)'''),
('code', r'''# O1: PCA. Explained variance and Recall@5 against dimension
from sklearn.decomposition import PCA                              # principal components
Q = (idx.enc.encode(['query: ' + q for q in facts.question], normalize_embeddings=True) if idx.enc is not None
     else idx.tfidf.transform(facts.question))                     # query vectors in the same space
pca_full = PCA(min(384, V.shape[0] - 1), random_state=0).fit(V)    # all components
cum = np.cumsum(pca_full.explained_variance_ratio_)                # cumulative variance
def recall5(dims):                                                 # Recall@5 with vectors cut to `dims` components
    p = PCA(dims, random_state=0).fit(V); Vd = p.transform(V)      # projected chunks
    if idx.enc is not None: Qd = p.transform(Q)                    # projected queries (e5)
    else: Qd = p.transform(svd.transform(Q))                       # same SVD, then the same PCA (stand-in)
    Vd /= np.linalg.norm(Vd, axis=1, keepdims=True) + 1e-9; Qd /= np.linalg.norm(Qd, axis=1, keepdims=True) + 1e-9  # cosine
    top = np.argsort(-(Qd @ Vd.T), axis=1)[:, :5]                  # top 5 chunks per question
    return np.mean([any(norm_text(qt) in norm_text(idx.df.text[j]) for j in row) for qt, row in zip(facts.quote, top)])
dims = [d for d in (384, 256, 128, 64, 32) if d <= pca_full.n_components_]  # dimensions tested
r5 = {d: recall5(d) for d in dims}                                 # recall per dimension
for d, v in r5.items(): log_result('optional', 'PCA Recall@5', f'{d} dims', 'Recall@5', float(v), FEAT)
fig, ax = plt.subplots(1, 2, figsize=(11, 4)); ax[0].plot(cum, color='#2E86AB'); ax[0].set(xlabel='components', ylabel='cumulative explained variance', title='PCA')
ax[1].plot(list(r5), list(r5.values()), 'o-', color='#E4572E'); ax[1].set(xlabel='dimensions', ylabel='Recall@5', title=f'Recall@5 vs dimension ({FEAT})'); plt.tight_layout()
plt.savefig(f'{FIG}/pca.png', dpi=150); plt.show()'''),
('code', r'''# O2: hierarchical clustering to drop near-duplicates; Recall@5 before and after
from scipy.cluster.hierarchy import linkage, fcluster, dendrogram  # agglomerative clustering
Z = {m: linkage(V, m, metric='euclidean') for m in ['single', 'average', 'ward']}  # three linkage rules
fig, ax = plt.subplots(1, 3, figsize=(15, 3.5))
for a, (m, z) in zip(ax, Z.items()): dendrogram(z, ax=a, no_labels=True, truncate_mode='level', p=8); a.set_title(f'{m} linkage')
plt.tight_layout(); plt.savefig(f'{FIG}/dendrograms.png', dpi=150); plt.show()
labels = fcluster(Z['average'], t=0.15, criterion='distance')      # chunks closer than 0.15 are near-duplicates
keep = pd.Series(range(len(V))).groupby(labels).first().values     # keep one chunk per near-duplicate group
dedup = Index(idx.df.iloc[sorted(keep)].to_dict('records'), dense=False)  # index without duplicates
b5 = recall_at_k(idx, facts.question, facts.quote, (5,), 'tfidf')[5]; a5 = recall_at_k(dedup, facts.question, facts.quote, (5,), 'tfidf')[5]
log_result('optional', 'near-duplicate removal', FEAT, 'chunks removed', int(len(V) - len(keep)))
log_result('optional', 'near-duplicate removal', 'TF-IDF retrieval', 'Recall@5 before', float(b5))
log_result('optional', 'near-duplicate removal', 'TF-IDF retrieval', 'Recall@5 after', float(a5))
print('removed', len(V) - len(keep), 'Recall@5', b5, '->', a5)'''),
('code', r'''# O4: K-means topics, used by the Browse topics tab of the app (elbow plot, 10 random initializations)
import json                                                        # topics file for the app
from sklearn.cluster import KMeans                                 # k-means
ks = range(2, 16); inertia = [KMeans(k, n_init=10, random_state=0).fit(V).inertia_ for k in ks]  # elbow curve
plt.figure(figsize=(5, 3.5)); plt.plot(list(ks), inertia, 'o-'); plt.xlabel('k'); plt.ylabel('inertia'); plt.title('Elbow'); plt.savefig(f'{FIG}/elbow.png', dpi=150); plt.show()
km = KMeans(10, n_init=10, random_state=0).fit(V)                  # 10 topics
terms = np.array(idx.tfidf.get_feature_names_out())                # vocabulary
topics = {}                                                        # topic name -> words and chunk ids
for t in range(10):
    rows = np.where(km.labels_ == t)[0]                            # chunks in this topic
    words = terms[np.asarray(idx.X[rows].mean(0)).ravel().argsort()[::-1][:6]]  # top TF-IDF words name the topic
    topics[f'Topic {t + 1}: ' + ', '.join(words[:3])] = {'top_words': list(words), 'chunks': list(idx.df.chunk_id.iloc[rows])}
json.dump(topics, open('data/topics.json', 'w', encoding='utf-8'), ensure_ascii=False, indent=1)  # read by app.py
log_result('optional', 'K-means topics', FEAT, 'topics', 10); list(topics)'''),
('code', r'''# O3: MobileNetV2 page-type classifier (needs the RVL-CDIP subset in data/vision/rvl and pretrained weights; run in Colab with a GPU)
if IN_COLAB and os.path.exists('data/vision/rvl'):
    import tensorflow as tf                                        # Keras ships with Colab
    from datasets import load_from_disk                            # RVL subset saved earlier
    ds = load_from_disk('data/vision/rvl')                         # train / validation / test splits
    def to_tf(split):                                              # images -> 224x224 RGB in [0, 1], one-hot labels
        X = np.stack([np.array(im.convert('RGB').resize((224, 224))) / 255.0 for im in ds[split]['image']]).astype('float32')
        return X, tf.keras.utils.to_categorical(ds[split]['label'], 16)
    Xtr, ytr = to_tf('train'); Xva, yva = to_tf('validation' if 'validation' in ds else 'test')
    aug = tf.keras.Sequential([tf.keras.layers.RandomRotation(3 / 360), tf.keras.layers.RandomTranslation(0.05, 0.05),
                               tf.keras.layers.RandomZoom(0.1), tf.keras.layers.RandomBrightness(0.1),
                               tf.keras.layers.GaussianNoise(0.02)])  # no horizontal flip: mirrored text is not a real page
    base = tf.keras.applications.MobileNetV2(input_shape=(224, 224, 3), include_top=False, pooling='avg'); base.trainable = False  # frozen extractor
    model = tf.keras.Sequential([aug, tf.keras.layers.Rescaling(2.0, offset=-1.0), base, tf.keras.layers.Dense(256, activation='relu'),
                                 tf.keras.layers.Dropout(0.3), tf.keras.layers.Dense(16, activation='softmax')])  # new head
    model.compile(tf.keras.optimizers.Adam(1e-3), 'categorical_crossentropy', ['accuracy'])
    model.fit(Xtr, ytr, validation_data=(Xva, yva), epochs=10, batch_size=32, callbacks=[tf.keras.callbacks.EarlyStopping(patience=2, restore_best_weights=True)])
    base.trainable = True; [setattr(l, 'trainable', False) for l in base.layers[:-30]]  # fine-tune only the top blocks
    model.compile(tf.keras.optimizers.Adam(1e-5), 'categorical_crossentropy', ['accuracy'])  # lower learning rate
    h = model.fit(Xtr, ytr, validation_data=(Xva, yva), epochs=5, batch_size=32)
    log_result('optional', 'MobileNetV2 page type', 'frozen + fine-tuned top blocks', 'validation accuracy', float(h.history['val_accuracy'][-1]))
else:
    log_pending('optional', 'MobileNetV2 page type', 'frozen + fine-tuned top blocks', 'validation accuracy')'''),
('md', '### O5 · QLoRA (only if everything else is finished)\nOutline: load Qwen2.5-3B in 4-bit with `bitsandbytes`, attach LoRA adapters (rank 16) with `peft`, train for one epoch on question/answer pairs built from the meeting facts that are NOT in the test split, then re-run the E3 scorer. Nothing in Stages 0 to 6 trains Qwen; the model arrives already trained.'),
]

NB['08_delivery'] = [
('md', '# 08 · Delivery (Stage 8)\nRebuilds the report and slides from `results/*.csv`. Re-run after the Colab runs fill in the pending rows.'),
('code', SETUP),
('code', r'''# Collect every results file into one table (for reading only; each component keeps its own file)
import glob                                                        # list result files
allres = pd.concat([pd.read_csv(f, dtype=str, keep_default_na=False).assign(component=os.path.basename(f)[:-4]) for f in sorted(glob.glob('results/*.csv'))])
print(len(allres), 'rows,', (allres.notes == PENDING).sum(), 'pending')  # how much is still to run
allres.head(20)'''),
('code', r'''# Build report/report.docx + report.pdf and report/slides.pptx
!python -m tools.build_report
if IN_COLAB:
    !npm -q install pptxgenjs
!node tools/build_slides.js'''),
]

os.makedirs('notebooks', exist_ok=True)                            # output folder
for name, cells in NB.items():                                     # write each notebook
    nb = nbf.v4.new_notebook()                                     # empty notebook
    nb.cells = [nbf.v4.new_markdown_cell(s) if t == 'md' else nbf.v4.new_code_cell(s) for t, s in cells]  # cells in order
    nb.metadata = {'kernelspec': {'name': 'python3', 'display_name': 'Python 3', 'language': 'python'}, 'colab': {'provenance': []}}  # Colab-friendly metadata
    nbf.write(nb, f'notebooks/{name}.ipynb')                       # save
print(len(NB), 'notebooks written')                                # summary
