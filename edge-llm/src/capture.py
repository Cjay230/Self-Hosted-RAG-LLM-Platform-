# What it does: turns recordings, scans, document pages and transcripts into chunks ready to search.
# What goes in: an audio file, a page image, or the stored pages and meetings in data/.
# What comes out: a transcript, the OCR text, error rates (WER, CER), or a list of chunk records.
"""Capture into the index (S2, S3, S4): Whisper transcription, EasyOCR on scans, cleaning and chunking."""
import os, re, json, unicodedata                                   # paths, regex, stored meetings, Unicode
from itertools import groupby                                      # groups OCR boxes into lines
from src.common import DATA, ntok, read_jsonl, tokenizer           # shared helpers

_WHISPER, _OCR = {}, {}                                            # loaded models, so each loads only once
SENT = re.compile(r'(?<=[.!?؟])\s+|\n+')                           # sentence ends: . ! ? and Arabic ؟, or a line break


def transcribe(audio_path, model_size='small', translate=False):
    """S2: speech to text with Whisper. translate=True outputs English for Arabic or French audio."""
    import whisper                                                 # openai-whisper (downloads weights on first use)
    if model_size not in _WHISPER: _WHISPER[model_size] = whisper.load_model(model_size)  # 'small' handles Arabic
    out = _WHISPER[model_size].transcribe(audio_path, task='translate' if translate else 'transcribe', fp16=False)  # fp16=False works on CPU
    return {'text': out['text'].strip(), 'language': out.get('language'),  # full text and detected language
            'segments': [(s['start'], s['end'], s['text'].strip()) for s in out['segments']]}  # timed pieces


def error_rate(r, h):
    """Edit distance (substitutions + deletions + insertions) divided by the reference length."""
    d = list(range(len(h) + 1))                                    # distances for an empty reference
    for i in range(1, len(r) + 1):                                 # over reference items
        prev, d[0] = d[0], i                                       # keep the diagonal; first column = i deletions
        for j in range(1, len(h) + 1):                             # over hypothesis items
            prev, d[j] = d[j], min(d[j] + 1, d[j - 1] + 1, prev + (r[i - 1] != h[j - 1]))  # cheapest of the three edits
    return d[len(h)] / max(len(r), 1)                              # errors per reference item


def wer(reference, hypothesis):
    """E10: word error rate, on lowercase words without punctuation."""
    words = lambda s: re.sub(r'[^\w\s]', ' ', unicodedata.normalize('NFKC', s).lower()).split()  # clean word list
    return error_rate(words(reference), words(hypothesis))


def cer(reference, hypothesis):
    """Character error rate (spaces ignored): OCR quality against the known text of a scan."""
    return error_rate(re.sub(r'\s+', '', reference), re.sub(r'\s+', '', hypothesis))


def ocr_page(image_path, language='en'):
    """S3: read a scanned or photographed page with EasyOCR and return its text, top to bottom."""
    import easyocr                                                 # OCR with Arabic, English and French models
    langs = ('ar', 'en') if language == 'ar' else ('en', 'fr')     # Arabic must be paired with English only
    if langs not in _OCR: _OCR[langs] = easyocr.Reader(list(langs), gpu=False, verbose=False)  # gpu=False works everywhere
    band = lambda b: round(b[0][0][1] / 25)                        # line number of a box: its y in 25-pixel bands
    boxes = sorted(_OCR[langs].readtext(image_path, paragraph=False), key=lambda b: (band(b), b[0][0][0]))  # by line, then x
    lines = [[text for _, text, _ in line] for _, line in groupby(boxes, band)]  # words of each line
    return '\n'.join(' '.join(l[::-1] if language == 'ar' else l) for l in lines)  # Arabic reads right to left


def norm_arabic(t):
    """Fix Arabic extraction problems: presentation forms, invisible direction marks, tatweel."""
    return re.sub('[‎‏‪-‮⁦-⁩ـ]', '', unicodedata.normalize('NFKC', t))


def chunk_text(text, max_tokens=500, overlap=50):
    """S4: cut text into chunks of at most max_tokens Qwen tokens, overlapping by about overlap tokens,
    never splitting a sentence (a sentence longer than max_tokens is cut by tokens as a last resort)."""
    tok, sents, chunks, cur = tokenizer(), [], [], []              # tokenizer, sentences, finished chunks, open chunk
    for s in filter(None, map(str.strip, SENT.split(text))):       # every non-empty sentence
        ids = tok.encode(s, add_special_tokens=False).ids          # its Qwen tokens
        sents += [s] if len(ids) <= max_tokens else [tok.decode(ids[i:i + max_tokens]) for i in range(0, len(ids), max_tokens)]  # keep, or cut
    for s in sents:
        if cur and ntok(' '.join(cur + [s])) > max_tokens:         # adding s would pass the limit
            chunks.append(' '.join(cur))                           # close the current chunk
            back = []                                              # sentences repeated in the next chunk
            while cur and ntok(' '.join([cur[-1]] + back)) <= overlap: back.insert(0, cur.pop())  # as many as fit the overlap
            cur = back                                             # next chunk starts with the overlap
        cur.append(s)                                              # add the sentence
    if cur: chunks.append(' '.join(cur))                           # last chunk
    return chunks


def record(doc_id, page, k, source_type, date, language, speaker, text, confidential, doc_type=''):
    """One chunk in the agreed format (INTERFACES.md) plus chunk_id and page for citations."""
    return {'chunk_id': f'{doc_id}_p{page}_c{k}', 'doc_id': doc_id, 'page': page,   # citation key, e.g. meeting_01_p1_c2
            'source_type': source_type, 'date': date, 'language': language,         # document / meeting / scan / minutes
            'speaker': speaker, 'doc_type': doc_type, 'text': text,                 # who spoke (meetings only)
            'confidential': bool(confidential), 'n_tokens': ntok(text)}             # access flag and size


def meeting_chunks(meeting_id, m, max_tokens=500, overlap=50):
    """Chunk a meeting transcript turn by turn; each chunk lists the speakers it contains."""
    text = '\n'.join(f'{who}: {said}' for who, said in m['lines'])  # "Speaker: sentence" lines
    return [record(meeting_id, 1, k, 'meeting', m['date'], m['language'],
                   ', '.join(sorted({w for w, _ in m['lines'] if f'{w}:' in c})),   # speakers heard in this chunk
                   f"{m['title']} ({m['date']}). " + c, m['confidential'], 'meeting')  # title and date help retrieval
            for k, c in enumerate(chunk_text(text, max_tokens, overlap), start=1)]


def build_chunks(max_tokens=500, overlap=50, include_minutes=True):
    """Every transcript, document page, scan and set of minutes becomes rows of data/chunks.jsonl."""
    load = lambda *p: read_jsonl(os.path.join(DATA, *p)) if os.path.exists(os.path.join(DATA, *p)) else []  # [] when missing
    pages = lambda rows, kind: [record(p['doc_id'], p.get('page', 1), k, p.get('source_type', kind), None, p['language'], None, c,
                                       p['confidential'], p.get('doc_type', '' if kind == 'document' else kind))  # one chunk record
                                for p in rows for k, c in enumerate(chunk_text(p['text'], max_tokens, overlap), start=1)]
    meetings = json.load(open(os.path.join(DATA, 'meetings', 'meetings.json'), encoding='utf-8'))  # transcripts
    return (pages(load('pages.jsonl'), 'document')                 # the 40-document archive, page by page
            + [c for mid, m in meetings.items() for c in meeting_chunks(mid, m, max_tokens, overlap)]  # the meetings
            + pages(load('scans', 'ocr.jsonl'), 'scan')            # OCR output of the five scans
            + (load('minutes.jsonl') if include_minutes else []))  # minutes written by generate_minutes (S7)
