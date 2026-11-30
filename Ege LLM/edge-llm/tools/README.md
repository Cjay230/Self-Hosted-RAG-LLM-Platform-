# tools — one-time builders

You don't need to run these; their output is already in the project.

---

## meetings_text.py — the scripts of the 6 sample meetings

**What you see when you open it (real lines):**
```python
"title": "Project Atlas kickoff",
("Rania Haddad", "Atlas is the offline document assistant we are building for the municipality pilot. The approved budget for Atlas is $185,000 for the first year."),
```

**Example:** every test question about Atlas's budget comes from that line.

---

## make_corpus.py — writes the meetings, test questions and scans

From `tools/make_corpus.py`:
```python
def write_facts():
    """facts.csv: 60 checkable facts, 20 per language, each with the exact quote it came from."""
    rows = []                                                      # one row per fact
    for i, (lang, q, a, typ, quote, src) in enumerate(FACTS, start=1):
        text = ' '.join(s for _, s in MEETINGS[src]['lines'])      # full text of the source meeting
        assert quote in text, f'quote not found in {src}: {quote}' # every quote must exist word for word
        rows.append({'id': f'f{i:02d}', 'language': lang, 'question': q, 'expected_answer': a,
                     'answer_type': typ, 'quote': quote, 'source': src,
    ...
```

**Example:** the `assert` line checks that the proof sentence "The approved budget for Atlas is $185,000" really appears word for word in meeting 1. If someone edits the meeting, the script stops instead of writing a broken test.

---

## run_ocr.py — reads the scans and the image-only PDFs

From `tools/run_ocr.py`:
```python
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
```

**Example:** it produced `data/scans/ocr.jsonl`, where `scan_03` has `cer: 0.126`.

---

## make_notebooks.py — writes the notebooks

**What it's for:** the 9 notebooks in `notebooks/` are generated from this one file, so they all share the same setup box.

From `tools/make_notebooks.py`:
```python
SETUP = r'''# Setup: works in a fresh Colab session and on a laptop
```

---

## build_report.py — writes report.docx and report.pdf

From `tools/build_report.py`:
```python
def v(comp, exp, setting, metric, fmt='{:.2f}'):
    """One value from the results, formatted; 'pending (Colab)' when it has not been measured yet."""
    m = R[(R.component == comp) & (R.experiment == exp) & (R.setting == setting) & (R.metric == metric)]  # matching row
    if m.empty or m.value.iloc[0] == '': return 'pending (Colab)'   # not measured here
    x = m.value.iloc[0]                                            # stored text
    try: return fmt.format(float(x))                               # numbers get the requested format
    except ValueError: return x                                    # text values stay as they are
```

**Example:** this is how "0.98" for keyword search gets into the report, and how unmeasured numbers become "pending (Colab)".

---

## build_slides.js and apply_theme.js — the slides

**What they're for:** `build_slides.js` makes the 9 slides from `report/summary.json`; `apply_theme.js` sets their colours. They run with Node.js, not Python.

From `tools/build_slides.js`:
```javascript
const S = JSON.parse(fs.readFileSync('report/summary.json', 'utf8'));   // key numbers written by build_report.py
const pres = new pptxgen(); pres.layout = 'LAYOUT_16x9'; pres.theme = { headFontFace: 'Cambria', bodyFontFace: 'Calibri' };  // 10 x 5.625 in canvas
```
