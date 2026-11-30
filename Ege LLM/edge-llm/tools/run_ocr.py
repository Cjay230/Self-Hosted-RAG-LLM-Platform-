"""S3 in batch: OCR the five scans and the three image-only archive documents (doc03, doc29, doc32)."""
import os, json, fitz, pandas as pd                                # paths, JSON, PDF rasterizing, manifest table
from src.common import DATA, read_jsonl, write_jsonl               # shared helpers
from src.capture import ocr_page, cer, norm_arabic                 # OCR, error rate, Arabic clean-up


def ocr_scans():
    """OCR each photographed scan and compare with its true text (character error rate)."""
    truth = json.load(open(os.path.join(DATA, 'scans', 'truth.json'), encoding='utf-8'))  # known text of each scan
    out = []                                                       # OCR records
    for t in truth:                                                # each scan
        text = ocr_page(os.path.join(DATA, 'scans', t['doc_id'] + '.jpg'), t['language'])  # read the photo
        if t['language'] == 'ar': text = norm_arabic(text)         # standard Arabic letters
        out.append({**t, 'text': text, 'cer': round(cer(t['text'], text), 4)})  # keep the OCR text and its error rate
    write_jsonl(os.path.join(DATA, 'scans', 'ocr.jsonl'), out)     # save for chunking
    return out


def ocr_scanned_docs():
    """Rasterize the image-only archive PDFs at 150 dpi, OCR every page and add them to pages.jsonl."""
    man = pd.read_csv(os.path.join(DATA, 'manifest.csv'))          # document list
    pages = [p for p in read_jsonl(os.path.join(DATA, 'pages.jsonl')) if p.get('source_type') != 'scan']  # drop older OCR pages
    for _, d in man[man.scanned == 'yes'].iterrows():              # doc03, doc29, doc32
        pdf = fitz.open(os.path.join(DATA, 'raw', d.language, d.filename))  # open the PDF
        for i, pg in enumerate(pdf, start=1):                      # each page
            png = f'/tmp/{d.doc_id}_p{i}.png'                      # temporary image
            pg.get_pixmap(dpi=150).save(png)                       # render the page as an image
            text = ocr_page(png, d.language)                       # OCR it
            if d.language == 'ar': text = norm_arabic(text)        # Arabic clean-up
            if len(text.split()) >= 5:                             # skip blank pages
                pages.append({'doc_id': d.doc_id, 'page': i, 'language': d.language, 'doc_type': d.doc_type,
                              'confidential': d.confidential == 'yes', 'source_type': 'scan', 'text': text})  # OCR page
    write_jsonl(os.path.join(DATA, 'pages.jsonl'), pages)          # save the archive pages including OCR pages
    return pages


if __name__ == '__main__':
    s = ocr_scans(); p = ocr_scanned_docs()                        # run both
    print([(x['doc_id'], x['cer']) for x in s]); print(sum(x.get('source_type') == 'scan' for x in p), 'OCR archive pages')  # summary
