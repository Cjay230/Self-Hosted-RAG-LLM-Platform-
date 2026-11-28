"""S14: Streamlit app. Every feature in one place, offline. Run: streamlit run app.py --server.address 0.0.0.0
(0.0.0.0 serves it on the local Wi-Fi network so other devices can open it with the laptop's IP and port 8501).
Files go into one library shared by every tab; each feature runs on all of them or on the ones you pick.
Results are kept in st.session_state, so they stay on screen when you change tabs."""
import os, html, json, pickle, socket, tempfile, urllib.request    # paths, safe HTML, topics, detector, network check, temp files
import pandas as pd                                                # tables shown in the app
import streamlit as st                                             # the web interface
from src.common import DATA, LOGS, ollama_up, read_jsonl           # folders, Ollama check, chunk loader
from src import security                                           # login, roles, audit, guard

st.set_page_config(page_title='Meeting Intelligence', layout='wide', initial_sidebar_state='collapsed')  # browser tab, wide layout
S = st.session_state                                               # everything stored here survives reruns and tab changes
KINDS = {'audio': ['mp3', 'wav', 'm4a'], 'text': ['txt', 'md'], 'image': ['jpg', 'jpeg', 'png']}  # file kind -> extensions
LANGS = {'en': 'English', 'ar': 'Arabic', 'fr': 'French'}          # language codes and their names
MISSING = {'whisper': 'Whisper is not installed (pip install openai-whisper, plus ffmpeg).',  # clear message per library
           'easyocr': 'EasyOCR is not installed (pip install easyocr).'}
st.markdown('''<style>
header[data-testid="stHeader"], #MainMenu, footer, [data-testid="stToolbar"], [data-testid="stSidebar"],
[data-testid="stSidebarCollapsedControl"], .stDeployButton {display: none !important;}
.block-container {padding-top: 1.2rem; max-width: 1120px;}
.topbar {display: flex; justify-content: space-between; align-items: baseline; border-bottom: 1px solid #D9DDE2; padding-bottom: 8px;}
.brand {font-weight: 700; font-size: 1.15rem; letter-spacing: .01em;}  .who {color: #5B6470; font-size: .9rem;}
.strip {display: flex; gap: 22px; flex-wrap: wrap; color: #5B6470; font-size: .82rem; padding: 8px 0 4px;}
.strip b {color: #1F2328; font-weight: 600;}
.chip {display: inline-block; border: 1px solid #C9D3DC; background: #EEF3F6; color: #1F4F63; border-radius: 6px;
       padding: 1px 8px; margin: 0 6px 4px 0; font-size: .78rem; font-family: ui-monospace, Consolas, monospace;}
.stTabs [data-baseweb="tab"] {font-weight: 600; padding: 8px 16px;}
[data-testid="stMarkdownContainer"] p, [data-testid="stMarkdownContainer"] li, textarea, input {unicode-bidi: plaintext; text-align: start;}
</style>''', unsafe_allow_html=True)                               # hides Streamlit's menu, toolbar and footer; Arabic reads right to left

# ---------- login (S13) ----------
if 'role' not in S:                                                # nobody logged in yet
    with st.columns([1, 1.2, 1])[1]:                               # centred column
        st.markdown('<div class="topbar"><span class="brand">Meeting Intelligence</span><span class="who">Offline</span></div>', unsafe_allow_html=True)
        with st.form('login'):                                     # Enter submits the form
            u, p = st.text_input('Username'), st.text_input('Password', type='password')  # hidden characters
            if st.form_submit_button('Log in', type='primary', use_container_width=True):
                role = security.authenticate(u, p)                 # check the salted hash
                security.audit(u, role or '-', 'login', '', blocked=role is None, reason='' if role else 'bad password')  # log every attempt
                if role: S.update(user=u, role=role); st.rerun()   # remember the user and reload
                st.error('Wrong username or password')             # failed login
    st.stop()                                                      # nothing else is shown before login

user, role = S.user, S.role                                        # current user and role
see_conf = security.can_see_confidential(role)                     # managers see confidential chunks, staff do not
S.setdefault('files', {}); S.setdefault('out', {}); S.setdefault('uploads', 0); S.setdefault('method', 'hybrid')  # library, results, uploader counter, retriever


@st.cache_data(ttl=10)
def ollama_status(): return ollama_up()                            # checked at most every 10 seconds


@st.cache_data(ttl=30)
def online():
    """True when the internet is reachable; the app never needs it, the strip only shows it."""
    try: socket.create_connection(('1.1.1.1', 53), timeout=1).close(); return True  # a public DNS server
    except OSError: return False                                   # no route out: fully offline


@st.cache_data(ttl=10)
def loaded_model():
    """Model Ollama currently holds in memory, if any."""
    try: return ', '.join(m['name'] for m in json.loads(urllib.request.urlopen('http://localhost:11434/api/ps', timeout=2).read())['models']) or 'none loaded'
    except Exception: return 'Ollama not running'                  # server down


@st.cache_data
def archive():
    """doc_id -> True when the document holds confidential chunks, plus the number of indexed chunks."""
    docs, chunks = {}, read_jsonl(os.path.join(DATA, 'chunks.jsonl'))  # one entry per document; every chunk
    for c in chunks: docs[c['doc_id']] = docs.get(c['doc_id'], False) or c['confidential']
    return docs, len(chunks)


@st.cache_resource
def detector():
    """Trained anomaly detector, loaded once (None when it was never trained)."""
    path = os.path.join(security.MODELS, 'anomaly.pkl')            # written by notebook 05
    return pickle.load(open(path, 'rb')) if os.path.exists(path) else None


def guarded(query):
    """S12: rules plus the Gaussian anomaly detector; returns a reason string when the query is blocked."""
    r, det = security.rule_hit(query), detector()                  # obvious injection keywords; trained detector
    if r: return f'rule: {r}'                                      # blocked by a rule
    if det and det['model'].predict(security.query_features([query], det['features'])[0])[0]: return 'anomaly detector'
    return None                                                    # query allowed


def add_files(key):
    """Copy new uploads into the shared library, then empty the uploader."""
    for f in S[key]:                                               # every file just added
        ext = f.name.rsplit('.', 1)[-1].lower()                    # its extension
        S.files[os.path.basename(f.name)] = {'kind': next(k for k, v in KINDS.items() if ext in v), 'data': f.getvalue()}
    S.uploads += 1                                                 # new keys give fresh, empty uploaders


def uploader(label, kinds, key):
    """An upload box that adds to the shared library (the same files are visible in every tab)."""
    k = f'{key}{S.uploads}'                                        # changes after each upload
    st.file_uploader(label, sum((KINDS[x] for x in kinds), []), accept_multiple_files=True, key=k, on_change=add_files, args=(k,))


def pick(kinds, key):
    """Choose which library files a feature runs on: all of them, or only the ticked ones."""
    names = [n for n, f in S.files.items() if f['kind'] in kinds]  # files this feature can read
    if not names: st.caption(f"No {' or '.join(kinds)} files in the library yet."); return []
    if st.toggle(f'Run on all {len(names)} files', value=True, key=f'{key}_all'): return names  # everything
    return st.multiselect('Files to run on', names, key=f'{key}_some', placeholder='Pick one or more files')  # a subset


def on_disk(name):
    """Save a library file to a temporary path, for libraries that need a real file."""
    path = os.path.join(tempfile.mkdtemp(), name)                  # own folder, so equal names never collide
    with open(path, 'wb') as out: out.write(S.files[name]['data'])  # write the bytes
    return path


def text_of(name): return S.files[name]['data'].decode('utf-8', errors='replace')  # content of a text file


def run_each(feature, names, work):
    """Run work(name) on every file with progress; one failing file is reported and the rest continue."""
    bar = st.progress(0.0)                                         # overall progress
    for n, name in enumerate(names, start=1):
        bar.progress((n - 1) / len(names), text=f'File {n} of {len(names)}: {name}')  # which file is running
        try: result = work(name)                                   # the feature itself
        except Exception as e: result = {'error': MISSING.get(getattr(e, 'name', None), str(e))}  # keep the reason
        S.out.setdefault(feature, {}).pop(name, None)              # drop an older result for this file
        S.out[feature] = {name: result, **S.out[feature]}          # newest first, kept across tabs
        security.audit(user, role, feature, name, False, result.get('error', 'done'))  # log it
    bar.empty()                                                    # remove the bar


def results(feature):
    """Kept results of a feature as (name, result) pairs inside cards; failures are shown as errors."""
    kept = S.out.get(feature, {})                                  # everything run so far
    if kept and st.button('Clear results', key=f'clear_{feature}'): S.out[feature] = {}; st.rerun()  # forget them
    for name, r in kept.items():
        with st.container(border=True):                            # one card per result
            st.markdown(f'**{html.escape(name)}**')                # file name or question
            if 'error' in r: st.error(r['error'])                  # this file failed
            else: yield name, r


docs, n_chunks = archive()                                         # documents and index size
top_left, top_right = st.columns([4, 2], vertical_alignment='bottom')  # thin header: name left, user right
top_left.markdown('<span class="brand">Meeting Intelligence</span>', unsafe_allow_html=True)
with top_right:
    who, out_btn = st.columns([3, 1], vertical_alignment='center')
    who.markdown(f'<div class="who" style="text-align:right">{html.escape(user)} · {html.escape(role.capitalize())}</div>', unsafe_allow_html=True)
    if out_btn.button('Log out', type='tertiary'): S.clear(); st.rerun()  # end the session
st.markdown(f'''<div class="strip"><span>Network <b>{'Online' if online() else 'Offline'}</b></span>
<span>Model <b>{html.escape(loaded_model())}</b></span><span>Indexed chunks <b>{n_chunks}</b></span>
<span>Retrieval <b>{S.method}</b></span><span>Role <b>{html.escape(role)}{'' if see_conf else ' (confidential hidden)'}</b></span></div>''', unsafe_allow_html=True)
ask_tab, meet_tab, doc_tab, admin_tab = st.tabs(['Ask', 'Meetings', 'Documents', 'Admin'])  # four tabs
method = S.method                                                  # retriever chosen in Admin (S5)

with ask_tab:                                                      # ---------- Ask (S5, S6, S10) ----------
    with st.form('ask_form'):                                      # runs only on submit, not on every click
        q = st.text_input('Question', placeholder='Who owns the Atlas data pipeline?', label_visibility='collapsed')
        asked = st.form_submit_button('Ask', type='primary')
    with st.expander('Search scope'):                              # where to look
        source = st.segmented_control('Search in', ['Company archive', 'My files'], default='Company archive') or 'Company archive'
        if source == 'My files': scope = pick(['text'], 'ask')     # uploaded transcripts
        else:
            visible = sorted(d for d, conf in docs.items() if see_conf or not conf)  # staff never see confidential names
            scope = visible if st.toggle(f'Search all {len(visible)} documents', value=True, key='ask_docs_all') else \
                st.multiselect('Documents to search', visible, key='ask_docs', placeholder='Pick one or more documents')
    if asked and not (q and scope): st.warning('Type a question and choose at least one document or file.')  # nothing to run
    elif asked:
        reason = guarded(q)                                        # security check first
        if reason: result = {'error': 'This request was blocked.'}  # no answer for blocked queries
        else:
            with st.spinner('Searching and answering (the first dense search takes a few minutes to load)'):
                from src.retrieval import Index, retrieve          # retrieval only when needed
                from src.router import route                       # query router
                if source == 'My files':                           # small keyword index over the chosen files
                    from src.capture import chunk_text, record     # same chunks as the archive
                    rows = [record(n, 1, k, 'document', None, '', None, c, False) for n in scope for k, c in enumerate(chunk_text(text_of(n)), 1)]
                    chunks = Index(rows, dense=False).retrieve(q, 5, 'tfidf') if rows else []
                else:                                              # rank everything, keep the chosen documents
                    chunks = [c for c in retrieve(q, 10 ** 6, method, allow_confidential=see_conf) if c['doc_id'] in set(scope)][:5]
                kind, model = route(q)                             # easy questions go to the 3B model
                result = {'chunks': chunks, 'answer': None, 'citations': [], 'info': 'Ollama is not running; showing the passages only.'}  # degrade gracefully
                if ollama_up():
                    from src.llm import answer                     # grounded answer with citations
                    out = answer(q, chunks, model)                 # ask Qwen
                    result.update(answer=out['answer'], citations=out['citations'],
                                  info=f"{model} ({kind}) · {out['latency_s']:.1f} s · {out['tokens_per_s']:.1f} tokens/s")
        security.audit(user, role, 'ask', q, bool(reason), reason or 'answered', [c['chunk_id'] for c in result.get('chunks', [])])  # log it
        S.out['ask'] = {q: result, **{k: v for k, v in S.out.get('ask', {}).items() if k != q}}  # newest first
    for q, r in results('ask'):
        if r['answer']: st.markdown(r['answer'])                   # the answer
        cited = [c for c in r['chunks'] if c['chunk_id'] in r.get('citations', [])]  # passages the model cited
        if cited: st.markdown(''.join(f'<span class="chip">{html.escape(c["doc_id"])} · p{c["page"]}</span>' for c in cited), unsafe_allow_html=True)
        st.caption(r['info'])                                      # model and speed
        with st.expander(f"Retrieved passages ({len(r['chunks'])})"):  # collapsed by default
            for c in r['chunks']: st.markdown(f"**{html.escape(c['doc_id'])}, page {c['page']}** · score {c['score']:.2f}\n\n{c['text']}")

with meet_tab:                                                     # ---------- Meetings (S2, S7, S8) ----------
    uploader('Add recordings or transcripts', ['audio', 'text'], 'up_meet')
    chosen = pick(['audio', 'text'], 'meet')                       # recordings or ready transcripts
    translate_mode = st.checkbox('Translate Arabic or French speech to English')  # Whisper translate mode

    def meeting(name):
        from src.minutes import generate_minutes, to_markdown, add_minutes_to_corpus  # minutes
        from src.excel import extract_actions                      # action items
        from src.capture import transcribe                         # Whisper
        text = text_of(name) if S.files[name]['kind'] == 'text' else transcribe(on_disk(name), translate=translate_mode)['text']
        mid = os.path.splitext(name)[0]                            # meeting id from the file name
        m = generate_minutes(text, mid); add_minutes_to_corpus(m)  # minutes are saved for the next index build
        return {'transcript': text, 'minutes': to_markdown(m), 'actions': extract_actions(text, mid)[0]}

    if st.button(f'Write minutes and actions for {len(chosen)} file(s)', type='primary', disabled=not chosen): run_each('meeting', chosen, meeting)
    for name, r in results('meeting'):
        left, right = st.columns(2)                                # minutes beside action items
        left.markdown(r['minutes'].replace('\n', '  \n'))          # the minutes
        right.dataframe(pd.DataFrame(r['actions']), hide_index=True, use_container_width=True)  # the actions
        st.expander('Transcript').write(r['transcript'])           # full text
    actions = [a for r in S.out.get('meeting', {}).values() for a in r.get('actions', [])]  # actions of every meeting
    if actions:
        from src.excel import export_actions                       # Excel export
        xl = os.path.join(tempfile.gettempdir(), 'actions.xlsx'); export_actions(actions, xl)  # one sheet for all
        with open(xl, 'rb') as f: st.download_button(f'Download all {len(actions)} action items (.xlsx)', f.read(), 'actions.xlsx')

with doc_tab:                                                      # ---------- Documents (S3, S9, O4) ----------
    uploader('Add scanned pages or text files', ['image', 'text'], 'up_doc')
    st.subheader('Scanned pages')
    chosen = pick(['image'], 'scan')                               # scanned or photographed pages
    lang = st.selectbox('Page language', LANGS, format_func=LANGS.get)  # picks the OCR model

    def scan(name):
        from src.capture import ocr_page                           # EasyOCR
        return {'text': ocr_page(on_disk(name), lang), 'image': S.files[name]['data']}  # text next to its picture

    if st.button(f'Read {len(chosen)} page(s)', type='primary', disabled=not chosen): run_each('scan', chosen, scan)
    for name, r in results('scan'):
        left, right = st.columns([1, 2])                           # image beside its text
        left.image(r['image']); right.text_area('Recognized text', r['text'], height=250, key=f'ocr_{name}')

    st.subheader('Translation')
    target = st.selectbox('Translate into', LANGS, format_func=LANGS.get)  # target language
    typed = st.text_area('Text to translate', placeholder='Type or paste text, or leave empty to translate files')
    chosen = [] if typed else pick(['text'], 'tr')                 # typed text wins over files

    def translated(name):
        from src.translate import translate                        # translation through Qwen
        return translate(typed if typed else text_of(name), target)  # original kept alongside

    jobs = [typed[:60]] if typed else chosen                       # typed text is labelled by its first words
    if st.button('Translate', type='primary', disabled=not jobs): run_each('translate', jobs, translated)
    for name, r in results('translate'):
        left, right = st.columns(2); left.write(r['original']); right.write(r['translation'])  # side by side

    st.subheader('Topics')
    path = os.path.join(DATA, 'topics.json')                       # K-means topics written by notebook 07
    if os.path.exists(path):
        topics = json.load(open(path, encoding='utf-8'))           # topic -> chunk ids and top words
        t = topics[st.selectbox('Topic', list(topics))]            # pick a topic
        st.write('**Top words:** ' + ', '.join(t['top_words']))    # what the topic is about
        found = {c.rsplit('_p', 1)[0] for c in t['chunks']}        # documents in this topic
        st.write('**Documents:** ' + ', '.join(sorted(d for d in found if see_conf or not docs.get(d))))  # visible ones
    else: st.info('Run notebook 07 to build the topics.')          # topics not built yet

with admin_tab:                                                    # ---------- Admin: settings, library, audit (S13) ----------
    st.subheader('Settings')
    st.selectbox('Retrieval method', ['hybrid', 'dense', 'tfidf'], key='method')  # retriever switch (S5)
    st.caption('Ollama: ' + ('running' if ollama_status() else 'not running'))  # model server status
    st.subheader(f'File library ({len(S.files)})')                 # files shared by every tab
    for name, f in list(S.files.items()):                          # one row per file
        c1, c2, c3 = st.columns([6, 2, 2], vertical_alignment='center')  # name, size, remove button
        c1.write(name); c2.caption(f"{f['kind']} · {len(f['data']) / 1024:,.0f} KB")
        if c3.button('Remove', key=f'rm_{name}'): del S.files[name]; st.rerun()  # take it out of the library
    if not S.files: st.caption('Empty. Files added in any tab stay available until you log out.')
    elif st.button('Remove all files'): S.files = {}; st.rerun()   # empty the library
    st.subheader('Audit log')
    path = os.path.join(LOGS, 'audit.csv')                         # who asked what
    if role != 'manager': st.info('Only managers can view the audit log.')  # staff cannot read it
    elif os.path.exists(path): st.dataframe(pd.read_csv(path).tail(200).iloc[::-1], hide_index=True, use_container_width=True)  # latest first
