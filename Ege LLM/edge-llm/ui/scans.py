import os
import tempfile
import streamlit as st
from ui.library import S, pick, kind, short_name, path_of, run_each, results, folder, load_library

LANGS = {'en': 'English', 'ar': 'Arabic', 'fr': 'French'}


def read(name, lang):
    from src.capture import ocr_page, pdf_pages_as_images
    if kind(name) != 'pdf':
        return {'text': ocr_page(path_of(name), lang)}
    pages = pdf_pages_as_images(path_of(name), tempfile.mkdtemp())
    parts = [f'--- Page {i} ---\n' + ocr_page(p, lang) for i, p in enumerate(pages, start=1)]
    return {'text': '\n\n'.join(parts)}


def save_text(name, text):
    with open(os.path.join(folder(), short_name(name) + '_ocr.txt'), 'w', encoding='utf-8') as f:
        f.write(text)
    S.files = load_library()


def picture(name, column):
    try:
        is_image = kind(name) == 'image'
    except KeyError:
        is_image = False
    if is_image:
        column.image(path_of(name))
    else:
        column.caption('📕 PDF')


def page():
    chosen = pick(['image', 'pdf'], 'scan')
    lang = st.selectbox('Page language', LANGS, format_func=LANGS.get, key='scan_lang')
    if st.button(f'Read {len(chosen)} file(s)', type='primary', disabled=not chosen):
        run_each('scan', chosen, lambda name: read(name, lang))
    for name, r in results('scan'):
        left, right = st.columns([1, 2])
        picture(name, left)
        right.text_area('Recognized text', r['text'], height=250, key=f'ocr_{name}')
        if right.button('Save this text to my library', key=f'save_{name}'):
            save_text(name, r['text'])
            st.rerun()
