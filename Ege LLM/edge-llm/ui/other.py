import os
import pandas as pd
import streamlit as st
from src.common import DATA, read_jsonl
from src import accounts
from ui.library import S, import_folder, folder, pick, text_of, run_each, results
from ui.ask import archive

LANGS = {'en': 'English', 'ar': 'Arabic', 'fr': 'French'}
LIMIT = 4000


def folder_import():
    if S.role != 'manager':
        return
    box = st.expander('Add everything from a folder on this laptop')
    path = box.text_input('Folder', value='~/Documents', key='import_path',
                          help='Every mp3, wav, m4a, txt, md, pdf, jpg and png directly inside it is copied in.')
    if box.button('Add files from this folder', key='import_go'):
        try:
            box.success(f'Added {import_folder(path)} file(s).')
        except OSError as e:
            box.error(f'Could not read that folder: {e.strerror}')
    box.caption(f'Tip: files you copy into {folder()} in Finder show up here automatically.')


def status(name):
    for feature in ('meeting', 'scan', 'translate'):
        r = S.out.get(feature, {}).get(name)
        if r:
            return 'Failed' if 'error' in r else 'Processed'
    return 'Ready'


def translate_page():
    target = st.selectbox('Translate into', LANGS, format_func=LANGS.get, key='tr_target')
    typed = st.text_area('Text to translate', placeholder='Type or paste text, or leave empty to translate files', key='tr_text')
    jobs = [typed[:60]] if typed else pick(['text', 'pdf'], 'tr')

    st.caption(f'Long documents are cut to their first {LIMIT:,} characters (the model reads only so much at once).')

    def work(name):
        from src.translate import translate
        return translate((typed if typed else text_of(name))[:LIMIT], target)

    if st.button('Translate', type='primary', disabled=not jobs):
        run_each('translate', jobs, work)
    for _, r in results('translate'):
        left, right = st.columns(2)
        left.write(r['original'])
        right.write(r['translation'])


@st.cache_data
def archive_chunks():
    return read_jsonl(os.path.join(DATA, 'chunks.jsonl'))


def topics(include_mine):
    from src.topics import build_topics
    from ui.ask import my_file_chunks
    mine = [n for n, f in S.files.items() if f['kind'] in ('text', 'pdf')] if include_mine else []
    return build_topics(archive_chunks() + my_file_chunks(mine)[0])


def visible_topics(include_mine):
    """Topic title -> (topic, documents this user may see)."""
    see = accounts.can_see_confidential(S.role)
    found = {}
    for t in topics(include_mine):
        docs = [d for d in t['docs'] if see or not archive().get(d['doc_id'])]
        if docs:
            found[' · '.join(w.capitalize() for w in t['top_words'][:3]) + f'  ({len(docs)} documents)'] = (t, docs)
    return found


def topics_page():
    """Carla's topic picker over Hadi's live K-means topics."""
    st.caption('Documents grouped into themes automatically (K-means on the words of each document).')
    include_mine = st.toggle('Include my files (text and PDF)', value=False, key='topics_mine')
    found = visible_topics(include_mine)
    if not found:
        st.info('No topics to show.')
        return
    t, docs = found[st.selectbox('Topic', list(found), key='topic_pick')]
    st.write('**Top words:** ' + ', '.join(t['top_words']))
    table = [{'Document': d['doc_id'], 'Language': LANGS.get(d['language'], d['language'] or '-'),
              'Type': d['kind'], 'Starts with': d['title']} for d in docs]
    st.dataframe(pd.DataFrame(table), hide_index=True, width='stretch')
