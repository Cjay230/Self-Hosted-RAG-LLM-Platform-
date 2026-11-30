import os
import json
import pandas as pd
import streamlit as st
from src.common import DATA, read_jsonl


def meetings():
    with open(os.path.join(DATA, 'meetings', 'meetings.json'), encoding='utf-8') as f:
        data = json.load(f)
    items = {}
    for mid, m in data.items():
        text = '\n'.join(f'{who}: {said}' for who, said in m['lines'])
        items[f"🏢 {mid} · {m['title']}"] = {'kind': 'text', 'text': text, 'confidential': m['confidential']}
    return items


def scans():
    with open(os.path.join(DATA, 'scans', 'truth.json'), encoding='utf-8') as f:
        truth = json.load(f)
    return {f"🏢 {s['doc_id']} · {s['title']}": {'kind': 'image', 'confidential': s['confidential'],
                                                 'path': os.path.join(DATA, 'scans', s['doc_id'] + '.jpg')}
            for s in truth}


def documents():
    pages = read_jsonl(os.path.join(DATA, 'pages.jsonl'))
    items = {}
    for row in pd.read_csv(os.path.join(DATA, 'manifest.csv')).itertuples():
        text = '\n'.join(p['text'] for p in pages if p['doc_id'] == row.doc_id)
        items[f'🏢 {row.doc_id} · {row.doc_type} ({row.language})'] = {
            'kind': 'pdf', 'text': text, 'confidential': row.confidential == 'yes',
            'path': os.path.join(DATA, 'raw', row.language, row.filename)}
    return items


@st.cache_data
def catalog(see_confidential):
    everything = {**meetings(), **scans(), **documents()}
    return {name: item for name, item in everything.items() if see_confidential or not item['confidential']}
