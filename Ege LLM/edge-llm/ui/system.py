import json
import socket
import urllib.request
import streamlit as st

OLLAMA = 'http://localhost:11434'


@st.cache_data(ttl=30)
def online():
    try:
        socket.create_connection(('1.1.1.1', 53), timeout=1).close()
        return True
    except OSError:
        return False


def ollama_models(path):
    try:
        reply = json.loads(urllib.request.urlopen(OLLAMA + path, timeout=2).read())
        return [m['name'] for m in reply['models']]
    except Exception:
        return None


@st.cache_data(ttl=10)
def loaded_model():
    names = ollama_models('/api/ps')
    if names is None:
        return 'Ollama not running'
    return ', '.join(names) or 'none loaded'


@st.cache_data(ttl=30)
def installed_models():
    names = ollama_models('/api/tags')
    return 'Ollama not running' if names is None else ', '.join(names) or 'none'
