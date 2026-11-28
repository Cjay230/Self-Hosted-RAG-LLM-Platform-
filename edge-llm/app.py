"""S14: Streamlit app. Every feature in one place, offline. Run: streamlit run app.py --server.address 0.0.0.0
(0.0.0.0 serves it on the local Wi-Fi network so other devices can open it with the laptop's IP and port 8501).
Layout: navigation on the left; on Home the knowledge library in the middle and the assistant chat on the right.
Files go into one library shared by every section; results are kept in st.session_state, so they stay on screen."""
import os, html, json, pickle, secrets, socket, tempfile, time, urllib.request  # paths, safe HTML, topics, detector, session tokens, network check, temp files, expiry
import pandas as pd                                                # tables shown in the app
import streamlit as st                                             # the web interface
from src.common import DATA, LOGS, ollama_up, read_jsonl           # folders, Ollama check, chunk loader
from src import security                                           # login, roles, audit, guard

st.set_page_config(page_title='Meeting Intelligence', layout='wide', initial_sidebar_state='expanded')  # browser tab, wide layout
S = st.session_state                                               # everything stored here survives reruns and section changes
KINDS = {'audio': ['mp3', 'wav', 'm4a'], 'text': ['txt', 'md'], 'image': ['jpg', 'jpeg', 'png']}  # file kind -> extensions
LANGS = {'en': 'English', 'ar': 'Arabic', 'fr': 'French'}          # language codes and their names
METHODS = ['hybrid', 'dense', 'tfidf']                             # retrievers (S5)
PAGES = {'Home': ':material/home:', 'Ask': ':material/forum:', 'Meetings': ':material/groups:', 'Documents': ':material/description:', 'Admin': ':material/shield_person:'}
MISSING = {'whisper': 'Whisper is not installed (pip install openai-whisper, plus ffmpeg).',  # clear message per library
           'easyocr': 'EasyOCR is not installed (pip install easyocr).'}
st.html('''<style>
header[data-testid="stHeader"] {background: transparent;}  #MainMenu, footer, .stDeployButton, [data-testid="stToolbar"] {display: none !important;}
[data-testid="stMarkdownContainer"] p, [data-testid="stMarkdownContainer"] li, textarea, input {unicode-bidi: plaintext; text-align: start;}
[class*="st-key-nav_"] button {justify-content: flex-start; padding-left: 14px;}
.st-key-hero {background: linear-gradient(120deg, #2A2540 0%, #3B2F6B 60%, #5B47B8 100%); border-radius: 18px; padding: 26px 28px;}
.st-key-hero h3, .st-key-hero p, .st-key-hero label {color: #FFFFFF !important;}
.st-key-hero button {background: #C6F36B !important; color: #1F1B2E !important; border: none !important; font-weight: 700;}
[class*="st-key-card_"] {background: #FFFFFF; border-radius: 16px; transition: box-shadow .15s;}
[class*="st-key-card_"]:hover {box-shadow: 0 6px 18px rgba(91, 71, 184, .14);}
[class*="st-key-feed_"] {background: #FFFFFF; border-radius: 14px;}
</style>''')                                                       # menu/footer hidden; Arabic right to left; left-aligned nav; banner, cards and feed colours

# ---------- login (S13) ----------
SESSION_HOURS = 4                                                  # a login stays valid this long after it happens


@st.cache_resource
def sessions():
    """Server-side store, shared by every browser tab: token -> (user, role, expiry time).
    It lives in the server's memory, so restarting the app logs everyone out."""
    return {}


def start_session(u, role):
    """After a successful login: a random token, remembered on the server and put in the address bar,
    so a browser refresh (which empties st.session_state) can log the same user back in."""
    store = sessions()                                             # tokens of every logged-in browser
    for t in [t for t, (_, _, expiry) in store.items() if expiry < time.time()]: del store[t]  # forget expired tokens
    token = secrets.token_urlsafe(32)                              # 256 random bits, impossible to guess
    store[token] = (u, role, time.time() + SESSION_HOURS * 3600)   # who it belongs to and until when
    st.query_params['session'] = token                             # survives a refresh because it is in the URL


if 'role' not in S and 'session' in st.query_params:               # a refresh: state is empty but the URL has a token
    saved = sessions().get(st.query_params['session'])             # None when unknown (for example after a restart)
    if saved and saved[2] > time.time(): S.update(user=saved[0], role=saved[1])  # still valid: restore the login
    else: del st.query_params['session']                           # unknown or expired: drop it and show the login form

if 'role' not in S:                                                # nobody logged in yet
    with st.columns([1, 1.2, 1])[1]:                               # centred column
        st.subheader('Meeting Intelligence'); st.caption('Runs on this laptop. Nothing leaves the building.')
        with st.form('login'):                                     # Enter submits the form
            u, p = st.text_input('Username'), st.text_input('Password', type='password')  # hidden characters
            if st.form_submit_button('Log in', type='primary', width='stretch'):
                role = security.authenticate(u, p)                 # check the salted hash
                security.audit(u, role or '-', 'login', '', blocked=role is None, reason='' if role else 'bad password')  # log every attempt
                if role: S.update(user=u, role=role); start_session(u, role); st.rerun()  # remember the user and reload
                st.error('Wrong username or password')             # failed login
    st.stop()                                                      # nothing else is shown before login

user, role = S.user, S.role                                        # current user and role
see_conf = security.can_see_confidential(role)                     # managers see confidential chunks, staff do not
for key, value in {'files': {}, 'out': {}, 'uploads': 0, 'method': 'hybrid', 'page': 'Home'}.items(): S.setdefault(key, value)  # library, results, uploader counter, retriever, section


@st.cache_data(ttl=10)
def ollama_status(): return ollama_up()                            # checked at most every 10 seconds


@st.cache_data(ttl=30)
def online():
    """True when the internet is reachable; the app never needs it, the sidebar only shows it."""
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
        S.files[os.path.basename(f.name)] = {'kind': next(k for k, v in KINDS.items() if ext in v), 'data': f.getvalue(),
                                             'added': time.strftime('%d %b, %H:%M')}  # when it was added
    S.uploads += 1                                                 # new keys give fresh, empty uploaders


def uploader(label, kinds, key):
    """An upload box that adds to the shared library (the same files are visible in every section)."""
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


def status(name):
    """What has happened to a library file, for the knowledge table."""
    for feature in ('meeting', 'scan', 'translate'):               # features that read files
        r = S.out.get(feature, {}).get(name)
        if r: return 'Failed' if 'error' in r else 'Processed'     # last run on this file
    return 'Searchable' if S.files[name]['kind'] == 'text' else 'Uploaded'  # text can be asked about at once


def run_each(feature, names, work):
    """Run work(name) on every file with progress; one failing file is reported and the rest continue."""
    bar = st.progress(0.0)                                         # overall progress
    for n, name in enumerate(names, start=1):
        bar.progress((n - 1) / len(names), text=f'File {n} of {len(names)}: {name}')  # which file is running
        try: result = work(name)                                   # the feature itself
        except Exception as e: result = {'error': MISSING.get(getattr(e, 'name', None), str(e))}  # keep the reason
        S.out.setdefault(feature, {}).pop(name, None)              # drop an older result for this file
        S.out[feature] = {name: result, **S.out[feature]}          # newest first, kept across sections
        security.audit(user, role, feature, name, False, result.get('error', 'done'))  # log it
    bar.empty()                                                    # remove the bar


def results(feature):
    """Kept results of a feature as (name, result) pairs inside cards; failures are shown as errors."""
    kept = S.out.get(feature, {})                                  # everything run so far
    if kept and st.button('Clear results', key=f'clear_{feature}', icon=':material/delete_sweep:', type='tertiary'): S.out[feature] = {}; st.rerun()
    for name, r in kept.items():
        with st.container(border=True):                            # one card per result
            st.markdown(f'**{html.escape(name)}**')                # file name
            if 'error' in r: st.error(r['error'])                  # this file failed
            else: yield name, r


def go(page): S.page = page                                        # sidebar navigation


docs, n_chunks = archive()                                         # documents and index size
with st.sidebar:                                                   # ---------- left pane: who, where, status ----------
    st.markdown('### :violet[Meeting] Intelligence')               # product name
    with st.container(border=True):                                # profile chip
        avatar, who = st.columns([1, 3], vertical_alignment='center')
        avatar.markdown(f'### :violet[{html.escape(user[:1].upper())}]')  # initial as an avatar
        who.markdown(f'**{html.escape(user)}**'); who.caption(f'{role.capitalize()} account')
    st.caption('WORKSPACE')
    for name, icon in PAGES.items():                               # one button per section; the current one is highlighted
        st.button(name, icon=icon, key=f'nav_{name}', type='primary' if S.page == name else 'tertiary', width='stretch', on_click=go, args=(name,))
    st.divider()
    st.caption('STATUS')
    st.caption(f"Network: **{'online' if online() else 'offline'}**  \nModel: **{loaded_model()}**  \n"
               f"Indexed chunks: **{n_chunks}**  \nRetrieval: **{S.method}**  \nConfidential: **{'visible' if see_conf else 'hidden'}**")
    if st.button('Log out', icon=':material/logout:', type='tertiary'):  # end the session everywhere
        sessions().pop(st.query_params.get('session', ''), None)   # the token stops working on the server
        st.query_params.clear(); S.clear(); st.rerun()             # and leaves the URL and this browser
method = S.method                                                  # retriever chosen in Admin (S5)


def ask(q, source, scope):
    """S5, S6, S10: guard, retrieve, route, answer with citations; the result is kept for the chat."""
    reason = guarded(q)                                            # security check first
    if reason: result = {'error': 'This request was blocked.'}     # no answer for blocked queries
    else:
        from src.retrieval import Index, retrieve                  # retrieval only when needed
        from src.router import route                               # query router
        if source == 'My files':                                   # small keyword index over the chosen files
            from src.capture import chunk_text, record             # same chunks as the archive
            rows = [record(n, 1, k, 'document', None, '', None, c, False) for n in scope for k, c in enumerate(chunk_text(text_of(n)), 1)]
            chunks = Index(rows, dense=False).retrieve(q, 5, 'tfidf') if rows else []
        else:                                                      # rank everything, keep the chosen documents
            chunks = [c for c in retrieve(q, 10 ** 6, method, allow_confidential=see_conf) if c['doc_id'] in set(scope)][:5]
        kind, model = route(q)                                     # easy questions go to the 3B model
        result = {'chunks': chunks, 'answer': None, 'citations': [], 'info': 'Ollama is not running; showing the passages only.'}  # degrade gracefully
        if ollama_up():
            from src.llm import answer                             # grounded answer with citations
            out = answer(q, chunks, model)                         # ask Qwen
            result.update(answer=out['answer'], citations=out['citations'],
                          info=f"{model} ({kind}) · {out['latency_s']:.1f} s · {out['tokens_per_s']:.1f} tokens/s")
    security.audit(user, role, 'ask', q, bool(reason), reason or 'answered', [c['chunk_id'] for c in result.get('chunks', [])])  # log it
    S.out['ask'] = {q: result, **{k: v for k, v in S.out.get('ask', {}).items() if k != q}}  # newest first


def show_answer(r):
    """One assistant message: the answer, its citations as badges, the passages folded away."""
    if 'error' in r: st.error(r['error']); return                  # blocked
    if r['answer']: st.markdown(r['answer'])                       # the answer
    for c in [c for c in r['chunks'] if c['chunk_id'] in r.get('citations', [])]:  # passages the model cited
        st.badge(f"{c['doc_id']} · p{c['page']}", icon=':material/format_quote:', color='blue')
    st.caption(r['info'])                                          # model and speed
    with st.expander(f"Retrieved passages ({len(r['chunks'])})"):  # collapsed by default
        for c in r['chunks']: st.markdown(f"**{html.escape(c['doc_id'])}, page {c['page']}** · score {c['score']:.2f}\n\n{c['text']}")


@st.cache_data
def corpus_info():
    """Meetings in the corpus (newest first), number of scans and of topics, for the dashboard."""
    meetings = json.load(open(os.path.join(DATA, 'meetings', 'meetings.json'), encoding='utf-8'))  # the six transcripts
    topics = os.path.join(DATA, 'topics.json')                     # written by notebook 07
    n_topics = len(json.load(open(topics, encoding='utf-8'))) if os.path.exists(topics) else 0
    return sorted(meetings.items(), key=lambda m: m[1]['date'], reverse=True), sum(d.startswith('scan_') for d in docs), n_topics


if S.page == 'Home':                                               # ---------- Home: dashboard ----------
    meetings, n_scans, n_topics = corpus_info()
    main, feed = st.columns([2.3, 1], gap='large')
    with main:
        st.markdown(f'### What do you want to work on today, {html.escape(user)}?')
        st.caption('Pick a task, or ask the knowledge base straight away below.')
        n_audio = sum(f['kind'] == 'audio' for f in S.files.values())  # recordings the user added
        cards = [('Ask', ':violet[:material/forum:]', 'Ask the knowledge base', f'{len(docs)} documents · {n_chunks} chunks'),
                 ('Meetings', ':orange[:material/groups:]', 'Meetings and minutes', f'{len(meetings)} transcripts · {n_audio} new recordings'),
                 ('Documents', ':blue[:material/document_scanner:]', 'Scanned pages', f'{n_scans} pages in the archive'),
                 ('Documents', ':green[:material/translate:]', 'Translate', 'English · Arabic · French'),
                 ('Documents', ':red[:material/hub:]', 'Browse topics', f'{n_topics} topics'),
                 ('Admin', ':gray[:material/manage_accounts:]', 'Account and admin', f'{role.capitalize()} account')]
        for row in range(0, len(cards), 2):                        # two cards per row
            for col, (n, (page, icon, title, count)) in zip(st.columns(2), enumerate(cards[row:row + 2], start=row)):
                with col.container(border=True, key=f'card_{n}'):  # one clickable task card
                    st.markdown(f'## {icon}'); st.markdown(f'**{title}**')
                    note, open_ = st.columns([3, 2], vertical_alignment='center')
                    note.caption(count); open_.button('Open', key=f'open_{n}', on_click=go, args=(page,), type='tertiary', icon=':material/arrow_forward:')
        with st.container(key='hero'):                             # dark banner with the quick question box
            st.markdown("### Ask your company's memory")
            st.markdown('Meetings, policies and scans in English, Arabic and French, answered with citations.')
            with st.form('hero_form', border=False):
                box, button = st.columns([4, 1], vertical_alignment='bottom')
                quick = box.text_input('Quick question', placeholder='Who owns the Atlas data pipeline?', label_visibility='collapsed')
                if button.form_submit_button('Search', width='stretch') and quick:
                    S.pending, S.page = quick, 'Ask'; st.rerun()   # answered on the Ask page, in the conversation
    with feed:
        title, refresh = st.columns([3, 2], vertical_alignment='center')
        title.markdown('### Activity'); title.caption('Latest meetings and your work')
        refresh.button('Refresh', icon=':material/refresh:', type='tertiary', key='feed_refresh')  # a click reruns the page
        with st.container(border=True, key='feed_session'):        # what this session has produced
            st.markdown('**This session**')
            st.caption(f"{len(S.out.get('ask', {}))} questions answered · {len(S.out.get('meeting', {}))} meetings processed · "
                       f"{len(S.out.get('scan', {}))} pages read · {len(S.files)} files in your library")
        st.caption('LATEST MEETINGS')
        for mid, m in [x for x in meetings if see_conf or not x[1]['confidential']][:4]:  # staff never see confidential titles
            with st.container(border=True, key=f'feed_{mid}'):
                st.markdown(f"**{html.escape(m['title'])}**")
                st.caption(f"{m['date']} · {len(m['lines'])} turns")
                st.badge(m['language'].upper(), color='violet' if m['language'] == 'fr' else 'orange' if 'ar' in m['language'] else 'blue')
                if m['confidential']: st.badge('Confidential', icon=':material/lock:', color='red')

elif S.page == 'Ask':                                              # ---------- Ask: knowledge library and assistant ----------
    middle, right = st.columns([1.1, 1], gap='large')
    with middle:
        st.subheader('Upload knowledge')
        uploader('Recordings, transcripts and scanned pages', ['text', 'audio', 'image'], 'up_home')
        st.caption(f'Company archive: {len(docs)} documents, {n_chunks} chunks indexed')
        st.markdown('**Your files**')
        if S.files:
            table = pd.DataFrame([{'File name': n, 'Type': f['kind'], 'Status': status(n), 'Added': f['added'],
                                   'Size': f"{len(f['data']) / 1024:,.0f} KB"} for n, f in S.files.items()])
            st.dataframe(table, hide_index=True, alt='Files in your library with their status')
        else: st.caption('No files yet. Add some above, then process them in Meetings or Documents.')
    with right:
        head, scope_box = st.columns([3, 1], vertical_alignment='center')
        head.markdown('**AI assistant**'); head.caption(f"Grounded answers with citations · {method} retrieval")
        with scope_box.popover('Scope', icon=':material/tune:', width='stretch'):  # where to look
            source = st.segmented_control('Search in', ['Company archive', 'My files'], default='Company archive') or 'Company archive'
            if source == 'My files': scope = pick(['text'], 'ask')  # uploaded transcripts
            else:
                visible = sorted(d for d, conf in docs.items() if see_conf or not conf)  # staff never see confidential names
                scope = visible if st.toggle(f'Search all {len(visible)} documents', value=True, key='ask_docs_all') else \
                    st.multiselect('Documents to search', visible, key='ask_docs', placeholder='Pick one or more documents')
        chat = st.container(height=520, border=True)               # scrolls like a chat window
        q = st.chat_input('Ask a question about your meetings and documents') or S.pop('pending', None)  # typed here, or sent from Home
        with chat:
            if not S.out.get('ask'):
                with st.chat_message('assistant'): st.markdown(f'Ask anything about the {len(docs)} indexed documents or your own files. Every answer cites its sources.')
            for asked, r in reversed(list(S.out.get('ask', {}).items())):  # oldest first, like a conversation
                with st.chat_message('user'): st.markdown(asked)
                with st.chat_message('assistant'): show_answer(r)
            if q and not scope: st.warning('Choose at least one document or file under Scope.')  # nothing to search
            elif q:
                with st.chat_message('user'): st.markdown(q)
                with st.chat_message('assistant'):
                    with st.spinner('Searching and answering (the first dense search takes a few minutes to load)'): ask(q, source, scope)
                st.rerun()                                         # show it in order with the rest of the conversation

elif S.page == 'Meetings':                                         # ---------- Meetings (S2, S7, S8) ----------
    st.subheader('Meetings'); st.caption('Transcribe recordings, then write minutes and extract action items to Excel.')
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
        right.dataframe(pd.DataFrame(r['actions']), hide_index=True, alt=f'Action items from {name}')  # the actions
        st.expander('Transcript').write(r['transcript'])           # full text
    actions = [a for r in S.out.get('meeting', {}).values() for a in r.get('actions', [])]  # actions of every meeting
    if actions:
        from src.excel import export_actions                       # Excel export
        xl = os.path.join(tempfile.gettempdir(), 'actions.xlsx'); export_actions(actions, xl)  # one sheet for all
        with open(xl, 'rb') as f: st.download_button(f'Download all {len(actions)} action items (.xlsx)', f.read(), 'actions.xlsx', icon=':material/download:')

elif S.page == 'Documents':                                        # ---------- Documents (S3, S9, O4) ----------
    st.subheader('Documents'); st.caption('Read scanned pages, translate text and browse the archive by topic.')
    uploader('Add scanned pages or text files', ['image', 'text'], 'up_doc')
    with st.container(border=True):
        st.markdown('**Scanned pages**')
        chosen = pick(['image'], 'scan')                           # scanned or photographed pages
        lang = st.selectbox('Page language', LANGS, format_func=LANGS.get)  # picks the OCR model

        def scan(name):
            from src.capture import ocr_page                       # EasyOCR
            return {'text': ocr_page(on_disk(name), lang), 'image': S.files[name]['data']}  # text next to its picture

        if st.button(f'Read {len(chosen)} page(s)', type='primary', disabled=not chosen): run_each('scan', chosen, scan)
        for name, r in results('scan'):
            left, right = st.columns([1, 2])                       # image beside its text
            left.image(r['image'], alt=f'Scanned page {name}'); right.text_area('Recognized text', r['text'], height=250, key=f'ocr_{name}')
    with st.container(border=True):
        st.markdown('**Translation**')
        target = st.selectbox('Translate into', LANGS, format_func=LANGS.get)  # target language
        typed = st.text_area('Text to translate', placeholder='Type or paste text, or leave empty to translate files')
        chosen = [] if typed else pick(['text'], 'tr')             # typed text wins over files

        def translated(name):
            from src.translate import translate                    # translation through Qwen
            return translate(typed if typed else text_of(name), target)  # original kept alongside

        jobs = [typed[:60]] if typed else chosen                   # typed text is labelled by its first words
        if st.button('Translate', type='primary', disabled=not jobs): run_each('translate', jobs, translated)
        for name, r in results('translate'):
            left, right = st.columns(2); left.write(r['original']); right.write(r['translation'])  # side by side
    with st.container(border=True):
        st.markdown('**Topics**')
        path = os.path.join(DATA, 'topics.json')                   # K-means topics written by notebook 07
        if os.path.exists(path):
            topics = json.load(open(path, encoding='utf-8'))       # topic -> chunk ids and top words
            t = topics[st.selectbox('Topic', list(topics))]        # pick a topic
            st.write('**Top words:** ' + ', '.join(t['top_words']))  # what the topic is about
            found = {c.rsplit('_p', 1)[0] for c in t['chunks']}    # documents in this topic
            st.write('**Documents:** ' + ', '.join(sorted(d for d in found if see_conf or not docs.get(d))))  # visible ones
        else: st.info('Run notebook 07 to build the topics.')      # topics not built yet

else:                                                              # ---------- Admin: profile, password, system, library, audit (S13) ----------
    st.subheader('Account and administration')
    log_path = os.path.join(LOGS, 'audit.csv')                     # who asked what
    log = pd.read_csv(log_path, dtype=str).fillna('') if os.path.exists(log_path) else pd.DataFrame(columns=['time', 'user', 'action', 'query', 'reason'])
    saved = sessions().get(st.query_params.get('session', ''))     # this browser's login, if it has a token
    profile, password = st.columns([3, 2], gap='medium')
    with profile, st.container(border=True, height='stretch'):
        st.markdown('**Profile**')
        avatar, who = st.columns([1, 5], vertical_alignment='center')
        avatar.markdown(f'## {html.escape(user[:1].upper())}')     # initial as an avatar
        who.markdown(f'**{html.escape(user)}**'); who.badge(role.capitalize(), icon=':material/badge:', color='blue')
        can = ['Ask questions with cited answers', 'Process meetings, scans and translations',
               'See confidential documents' if see_conf else 'Confidential documents are hidden', 'Read the audit log' if role == 'manager' else 'No access to the audit log']
        st.markdown('\n'.join(f'- {c}' for c in can))              # what this role allows
        if saved: st.caption(f"Signed in {time.strftime('%d %b, %H:%M', time.localtime(saved[2] - SESSION_HOURS * 3600))} · "
                             f"session ends in {max(0, (saved[2] - time.time()) / 3600):.1f} h")
        mine = log[log.user == user]                               # this user's own events
        a, b, c = st.columns(3)
        a.metric('Questions this session', len(S.out.get('ask', {}))); b.metric('Files in library', len(S.files))
        c.metric('Logged events', len(mine))
        if len(mine): st.dataframe(mine[['time', 'action', 'query', 'reason']].tail(5).iloc[::-1], hide_index=True, alt='Your latest actions')
    with password, st.container(border=True, height='stretch'):
        st.markdown('**Change password**')
        with st.form('password', clear_on_submit=True, border=False):  # fields empty again after submitting
            old = st.text_input('Current password', type='password')
            new = st.text_input('New password', type='password')
            again = st.text_input('Repeat new password', type='password')
            if st.form_submit_button('Update password', type='primary'):
                if security.authenticate(user, old) is None: st.error('Current password is wrong.')  # prove it is really you
                elif len(new) < 8: st.error('Use at least 8 characters.')
                elif new != again: st.error('The two new passwords differ.')
                else:
                    security.add_user(user, new, role)             # new salt and hash, same role
                    security.audit(user, role, 'password', '', False, 'changed'); st.success('Password updated.')
    with st.container(border=True):
        st.markdown('**System**')
        try: installed = ', '.join(m['name'] for m in json.loads(urllib.request.urlopen('http://localhost:11434/api/tags', timeout=2).read())['models'])
        except Exception: installed = 'Ollama not running'         # server down
        s1, s2 = st.columns(2)
        s1.markdown(f"Ollama: **{'running' if ollama_status() else 'not running'}**  \nInstalled models: **{installed}**  \n"
                    f"In memory now: **{loaded_model()}**  \nNetwork: **{'online' if online() else 'offline'}**")
        s2.markdown(f'Indexed documents: **{len(docs)}**  \nIndexed chunks: **{n_chunks}**  \n'
                    f'Languages: **English, Arabic, French**  \nSession length: **{SESSION_HOURS} h**')
        S.method = st.selectbox('Retrieval method', METHODS, index=METHODS.index(S.method))  # kept outside the widget, so it survives navigation
    with st.container(border=True):
        st.markdown(f'**File library ({len(S.files)})**')          # files shared by every section
        for name, f in list(S.files.items()):                      # one row per file
            c1, c2, c3 = st.columns([6, 2, 2], vertical_alignment='center')  # name, size, remove button
            c1.write(name); c2.caption(f"{f['kind']} · {len(f['data']) / 1024:,.0f} KB")
            if c3.button('Remove', key=f'rm_{name}', icon=':material/close:', type='tertiary'): del S.files[name]; st.rerun()
        if not S.files: st.caption('Empty. Files added in any section stay available until you log out.')
        elif st.button('Remove all files'): S.files = {}; st.rerun()  # empty the library
    with st.container(border=True):
        st.markdown('**Audit log**')
        if role != 'manager': st.info('Only managers can view the audit log.')  # staff cannot read it
        else: st.dataframe(log.tail(200).iloc[::-1], hide_index=True, alt='Latest audit log entries')  # latest first, blanks instead of None
