"""Documents page in Carla's layout: scanned pages, translation and topics as three cards on one page,
each running Hadi's backend (EasyOCR with scanned-PDF support, Qwen translation, live K-means topics)."""
import streamlit as st
from ui.library import uploader
from ui import scans, other


def page():
    uploader('Add scanned pages, PDFs or text files', ['image', 'pdf', 'text'], 'up_doc')
    with st.container(border=True):
        st.markdown(':blue[:material/document_scanner:] **Scanned pages**')
        scans.page()
    with st.container(border=True):
        st.markdown(':green[:material/translate:] **Translation**')
        other.translate_page()
    with st.container(border=True):
        st.markdown(':orange[:material/explore:] **Topics**')
        other.topics_page()
