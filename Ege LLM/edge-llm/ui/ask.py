"""Ask page: Carla's layout (knowledge library on the left, assistant chat on the right) over Hadi's
retrieval, routing, grounded answers, security rules and anomaly detector."""
import os
import time
import pickle
import pandas as pd
import streamlit as st
from src import security
from src.common import DATA, read_jsonl, ollama_up
from ui.library import S, pick, text_of, save_results, uploader

ARCHIVE_NOTE = ('The company archive is the built-in sample collection: 40 policy, manual, report and code documents, '
                '6 meetings and 5 scans in English, Arabic and French.')


@st.cache_data
def archive():
    docs = {}
    for c in read_jsonl(os.path.join(DATA, 'chunks.jsonl')):
        docs[c['doc_id']] = docs.get(c['doc_id'], False) or c['confidential']
    return docs


@st.cache_resource
def detector():
    path = os.path.join(security.MODELS, 'anomaly.pkl')
    if not os.path.exists(path):
        return None
    with open(path, 'rb') as f:
        return pickle.load(f)


def unusual(question):
    det = detector()
    try:
        return bool(det and det['model'].predict(security.query_features([question], det['features'])[0])[0])
    except Exception:
        return False


def my_file_chunks(names):
    from src.chunking import chunk_text, record
    rows, skipped = [], []
    for name in names:
        try:
            rows += [record(name, k, c, {}) for k, c in enumerate(chunk_text(text_of(name)), start=1)]
        except Exception:
            skipped.append(name)
    return rows, skipped


def archive_search(question, names, method):
    from src.retrieval import retrieve
    allowed = security.can_see_confidential(S.role)
    try:
        ranked = retrieve(question, 10 ** 6, method, allow_confidential=allowed)
        note = ''
    except RuntimeError:
        ranked = retrieve(question, 10 ** 6, 'tfidf', allow_confidential=allowed)
        note = 'Meaning search is unavailable (e5 model not downloaded), so keyword search was used.'
    return [c for c in ranked if c['doc_id'] in set(names)][:5], note


def search(question, scope, method):
    from src.retrieval import Index
    source, names = scope
    if source != 'My files':
        return archive_search(question, names, method)
    rows, skipped = my_file_chunks(names)
    chunks = Index(rows, dense=False).retrieve(question, 5, 'tfidf') if rows else []
    return chunks, ('Skipped (no text inside): ' + ', '.join(skipped)) if skipped else ''


def answer(question, scope, method):
    from src.router import route
    chunks, note = search(question, scope, method)
    kind, model = route(question)
    result = {'chunks': chunks, 'answer': None, 'note': note,
              'info': 'Ollama is not running; showing the passages only.'}
    if ollama_up():
        from src.llm import answer as cited_answer
        out = cited_answer(question, chunks, model)
        result.update(answer=out['answer'], citations=out['citations'], info=f"{model} ({kind}) · {out['latency_s']:.1f} s · {out['tokens_per_s']:.1f} tokens/s")
    return result


def choose_scope():
    source = st.segmented_control('Search in', ['Company archive', 'My files'], default='Company archive', key='ask_src')
    if source == 'My files':
        return source, pick(['text', 'pdf'], 'ask', ('My files',))
    st.caption(ARCHIVE_NOTE)
    see = security.can_see_confidential(S.role)
    docs = sorted(d for d, conf in archive().items() if see or not conf)
    if st.toggle(f'Search all {len(docs)} documents', value=True, key='ask_docs_all'):
        return 'Company archive', docs
    return 'Company archive', st.multiselect('Documents to search', docs, key='ask_docs', placeholder='Pick documents')


def handle(question, scope, method):
    rule = security.rule_hit(question, S.role)
    if rule:
        result = {'error': 'This request was blocked by a security rule.'}
    else:
        with st.spinner('Searching and answering (the first meaning search takes a few minutes to load)'):
            result = answer(question, scope, method)
        if unusual(question):
            result['note'] += ' This question looked unusual to the anomaly detector, so it was logged for review.'
    reason = f'rule: {rule}' if rule else ('flagged: anomaly detector' if 'unusual' in result.get('note', '') else 'answered')
    chunks = [c['chunk_id'] for c in result.get('chunks', [])]
    security.audit((S.user, S.role), 'ask', question, {'blocked': bool(rule), 'reason': reason, 'chunks': chunks})
    S.out['ask'] = {question: result, **{k: v for k, v in S.out.get('ask', {}).items() if k != question}}
    save_results()


def show_answer(r):
    if 'error' in r:
        st.error(r['error'])
        return
    if r.get('note'):
        st.caption(':orange[:material/warning:] ' + r['note'].strip())
    if r['answer']:
        st.markdown(r['answer'])
    cited = [c for c in r['chunks'] if c['chunk_id'] in r.get('citations', [])]
    for c in cited:
        st.badge(f"{c['doc_id']} · p{c['page']}", icon=':material/format_quote:', color='blue')
    st.caption(r['info'])
    with st.expander(f"Retrieved passages ({len(r['chunks'])})"):
        for c in r['chunks']:
            st.markdown(f"**{c['doc_id']}, page {c['page']}** · score {float(c['score']):.2f}\n\n{c['text']}")


def conversation():
    history = list(S.out.get('ask', {}).items())
    if not history:
        st.chat_message('assistant').markdown('Ask anything about the company documents or your own files. '
                                              'Every answer cites its sources.')
    for question, r in reversed(history):
        st.chat_message('user').markdown(question)
        with st.chat_message('assistant'):
            show_answer(r)


def library_table():
    """The user's files with their kind, status, size and when they were added."""
    from ui.other import status
    if not S.files:
        st.caption('No files yet. Add some above, then process them in Meetings or Documents.')
        return
    rows = [{'File name': n, 'Type': f['kind'], 'Status': status(n),
             'Added': time.strftime('%d %b, %H:%M', time.localtime(os.path.getmtime(f['path']))),
             'Size': f"{os.path.getsize(f['path']) / 1024:,.0f} KB"} for n, f in S.files.items()]
    st.dataframe(pd.DataFrame(rows), hide_index=True, width='stretch')


def knowledge():
    """Left pane: upload knowledge into the library and see what is in it."""
    from ui.other import folder_import
    st.subheader('Upload knowledge')
    uploader('Recordings, transcripts, PDFs and scanned pages', ['text', 'pdf', 'audio', 'image'], 'up_ask')
    folder_import()
    st.caption(f'Company archive: {len(archive())} documents indexed')
    st.markdown('**Your files**')
    library_table()


def assistant(method):
    """Right pane: the chat, with the search scope in a popover."""
    head, scope_box = st.columns([3, 1], vertical_alignment='center')
    head.markdown('**AI assistant**')
    head.caption(f'Grounded answers with citations · {method} retrieval')
    with scope_box.popover('Scope', icon=':material/tune:', width='stretch'):
        scope = choose_scope()
        if S.out.get('ask') and st.button('Clear conversation', key='clear_ask', icon=':material/delete_sweep:'):
            S.out['ask'] = {}
            save_results()
    chat = st.container(height=520, border=True)
    question = st.chat_input('Ask a question about your meetings and documents') or S.pop('pending', None)
    with chat:
        conversation()
        if question and not scope[1]:
            st.warning('Choose at least one document or file under Scope.')
        elif question:
            st.chat_message('user').markdown(question)
            with st.chat_message('assistant'):
                handle(question, scope, method)
            st.rerun()


def page(method):
    middle, right = st.columns([1.1, 1], gap='large')
    with middle:
        knowledge()
    with right:
        assistant(method)
