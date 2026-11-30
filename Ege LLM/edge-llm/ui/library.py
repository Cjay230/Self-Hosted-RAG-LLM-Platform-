import os
import re
import json
import streamlit as st
from src.common import DATA
from src import accounts
from ui import company

S = st.session_state
KINDS = {'audio': ['mp3', 'wav', 'm4a'], 'text': ['txt', 'md'], 'pdf': ['pdf'], 'image': ['jpg', 'jpeg', 'png']}
ICONS = {'audio': '🎙️', 'text': '📄', 'pdf': '📕', 'image': '🖼️'}
MISSING = {'whisper': 'Whisper is not installed (pip install openai-whisper, plus ffmpeg).',
           'easyocr': 'EasyOCR is not installed (pip install easyocr).',
           'fitz': 'PyMuPDF is not installed (pip install pymupdf).'}


def folder():
    path = os.path.join(DATA, 'library', re.sub(r'[^\w-]', '_', S.user))
    os.makedirs(path, exist_ok=True)
    return path


def kind_of(name):
    ext = name.rsplit('.', 1)[-1].lower()
    return next((k for k, exts in KINDS.items() if ext in exts), None)


def load_library():
    names = [n for n in sorted(os.listdir(folder())) if not n.startswith(('_', '.')) and kind_of(n)]
    return {n: {'kind': kind_of(n), 'path': os.path.join(folder(), n)} for n in names}


def results_file():
    return os.path.join(folder(), '_results.json')


def start():
    S.files = load_library()
    if 'out' in S:
        return
    S.out = {}
    if os.path.exists(results_file()):
        with open(results_file(), encoding='utf-8') as f:
            S.out = json.load(f)


def save_results():
    as_number = lambda o: float(o) if hasattr(o, '__float__') else str(o)
    with open(results_file(), 'w', encoding='utf-8') as f:
        json.dump(S.out, f, ensure_ascii=False, default=as_number)


def add_files(key=None):
    for upload in S[key or f'up{S.uploads}']:
        with open(os.path.join(folder(), os.path.basename(upload.name)), 'wb') as out:
            out.write(upload.getvalue())
    S.files = load_library()
    S.uploads += 1


def uploader(label, kinds, key):
    """An upload box that saves into the user's library (Carla's design: one in Ask, Meetings and Documents)."""
    k = f'{key}{S.uploads}'
    st.file_uploader(label, sum((KINDS[x] for x in kinds), []), accept_multiple_files=True, key=k,
                     on_change=add_files, args=(k,))


def import_folder(path):
    import shutil
    path = os.path.expanduser(path.strip())
    names = [n for n in sorted(os.listdir(path)) if kind_of(n) and not n.startswith('.')]
    for name in names:
        shutil.copy2(os.path.join(path, name), os.path.join(folder(), name))
    S.files = load_library()
    return len(names)


def remove_file(name):
    os.remove(S.files[name]['path'])
    S.files = load_library()


def company_files():
    return company.catalog(accounts.can_see_confidential(S.role))


def entry(name):
    return S.files.get(name) or company_files()[name]


def short_name(name):
    return os.path.splitext(name.replace('🏢 ', '').split(' · ')[0])[0]


def kind(name):
    return entry(name)['kind']


def path_of(name):
    return entry(name)['path']


def text_of(name):
    item = entry(name)
    if 'text' in item:
        return item['text']
    if item['kind'] != 'pdf':
        with open(item['path'], encoding='utf-8', errors='replace') as f:
            return f.read()
    from src.capture import pdf_text
    text = pdf_text(item['path'])
    if not text:
        raise ValueError('This PDF has no text in it (it is a scanned PDF). Read it in Scans, then save the text.')
    return text


def pick(kinds, key, sources=('My files', 'Company files')):
    source = sources[0]
    if len(sources) > 1:
        source = st.segmented_control('Files from', list(sources), default=sources[0], key=f'{key}_src') or sources[0]
    pool = company_files() if source == 'Company files' else S.files
    names = [n for n, f in pool.items() if f['kind'] in kinds]
    if not names:
        st.info(f"No {' or '.join(kinds)} files here yet. Add your own with the upload box, or switch to Company files.")
        return []
    if st.toggle(f'Run on all {len(names)} files', value=source != 'Company files', key=f'{key}_all_{source}'):
        return names
    return st.multiselect('Files to run on', names, key=f'{key}_some_{source}', placeholder='Pick one or more files')


def run_one(feature, name, work):
    try:
        result = work(name)
    except Exception as e:
        result = {'error': MISSING.get(getattr(e, 'name', None), str(e))}
    kept = {k: v for k, v in S.out.get(feature, {}).items() if k != name}
    S.out[feature] = {name: result, **kept}
    accounts.audit((S.user, S.role), feature, name, {'reason': result.get('error', 'done')})


def run_each(feature, names, work):
    bar = st.progress(0.0)
    for n, name in enumerate(names, start=1):
        bar.progress((n - 1) / len(names), text=f'File {n} of {len(names)}: {name}')
        run_one(feature, name, work)
    bar.empty()
    save_results()


def results(feature):
    kept = S.out.get(feature, {})
    if kept and st.button('Clear results', key=f'clear_{feature}', icon=':material/delete_sweep:', type='tertiary'):
        S.out[feature] = {}
        save_results()
        st.rerun()
    for name, r in kept.items():
        card = st.container(border=True)
        card.markdown(f'**{name}**')
        if 'error' in r:
            card.error(r['error'])
            continue
        with card:
            yield name, r
