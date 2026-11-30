"""Stage 1: write the generated meeting corpus, facts.csv, the unanswerable questions and five synthetic scans.
Run from the project root: python -m tools.make_corpus"""
import os, json, random                                            # paths, JSON output, reproducible randomness
import numpy as np, pandas as pd                                   # image noise and CSV tables
from PIL import Image, ImageDraw, ImageFont, ImageFilter           # drawing and distorting the scan images
from src.common import DATA                                        # data folder
from tools.meetings_text import MEETINGS, FACTS, UNANSWERABLE, SCANS  # the generated content

random.seed(7); np.random.seed(7)                                  # same scans on every run
MDIR, SDIR = os.path.join(DATA, 'meetings'), os.path.join(DATA, 'scans')  # output folders
os.makedirs(MDIR, exist_ok=True); os.makedirs(SDIR, exist_ok=True) # create them


def write_meetings():
    """Save each meeting as a readable script (reference transcript) and all of them as meetings.json."""
    for mid, m in MEETINGS.items():                                # each of the six meetings
        head = f"{m['title']}\nDate: {m['date']}\nLanguage: {m['language']}\n\n"  # header of the script
        body = '\n'.join(f'{who}: {said}' for who, said in m['lines'])  # one "Speaker: text" line per turn
        open(os.path.join(MDIR, f'{mid}.txt'), 'w', encoding='utf-8').write(head + body + '\n')  # script file
    json.dump(MEETINGS, open(os.path.join(MDIR, 'meetings.json'), 'w', encoding='utf-8'), ensure_ascii=False, indent=1)  # machine copy


def write_facts():
    """facts.csv: 60 checkable facts, 20 per language, each with the exact quote it came from."""
    rows = []                                                      # one row per fact
    for i, (lang, q, a, typ, quote, src) in enumerate(FACTS, start=1):
        text = ' '.join(s for _, s in MEETINGS[src]['lines'])      # full text of the source meeting
        assert quote in text, f'quote not found in {src}: {quote}' # every quote must exist word for word
        rows.append({'id': f'f{i:02d}', 'language': lang, 'question': q, 'expected_answer': a,
                     'answer_type': typ, 'quote': quote, 'source': src,
                     'confidential': MEETINGS[src]['confidential']})  # confidential facts need manager access
    df = pd.DataFrame(rows)                                        # table of facts
    assert len(df) == 60 and (df.language.value_counts() == 20).all()  # 60 rows, 20 per language
    df.to_csv(os.path.join(DATA, 'facts.csv'), index=False)        # save
    pd.DataFrame(UNANSWERABLE, columns=['language', 'question']).to_csv(os.path.join(DATA, 'unanswerable.csv'), index=False)  # 20 refusal questions
    return df


def font(lang, size):
    """A font that covers the language: DejaVu Sans has Latin and Arabic glyphs."""
    return ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf', size)  # same font for all pages


def render_scan(doc_id, lang, title, text):
    """Draw a printed page, then make it look photographed: tilt, perspective, shadow, blur, noise, JPEG."""
    W, H = 1240, 1754                                              # A4 at 150 dpi
    page = Image.new('L', (W, H), 250)                             # off-white paper
    d = ImageDraw.Draw(page)                                       # drawing surface
    rtl = lang == 'ar'                                             # Arabic is written right to left
    x = W - 120 if rtl else 120                                    # margin on the reading side
    anchor = 'ra' if rtl else 'la'                                 # right-aligned for Arabic, left-aligned otherwise
    d.text((x, 150), title, font=font(lang, 44), fill=20, anchor=anchor, direction='rtl' if rtl else None)  # title
    y = 260                                                        # first body line
    for line in text.split('\n'):                                  # body lines
        d.text((x, y), line, font=font(lang, 32), fill=35, anchor=anchor, direction='rtl' if rtl else None)  # one line
        y += 70                                                    # line spacing
    if 'Sign' in text or 'Signature' in text or 'المسؤول' in text:   # pages with a signature get a pen scribble
        pts = [(700 + i * 12, y + 40 + int(18 * np.sin(i / 2))) for i in range(30)]  # wavy pen stroke
        d.line(pts, fill=60, width=4)                              # draw the signature
    img = page.rotate(random.uniform(-3, 3), expand=True, fillcolor=120, resample=Image.BICUBIC)  # hand-held tilt
    w, h = img.size                                                # size after rotation
    dx, dy = int(w * 0.04), int(h * 0.03)                          # strength of the perspective distortion
    img = img.transform((w, h), Image.QUAD, (dx, 0, 0, h, w, h - dy, w - dx, dy), resample=Image.BICUBIC, fillcolor=120)  # camera angle
    shade = np.linspace(1.0, 0.75, w)[None, :] * np.ones((h, 1))   # shadow getting darker toward one side
    arr = np.asarray(img, dtype=np.float32) * shade                # apply the shadow
    arr += np.random.normal(0, 8, arr.shape)                       # sensor noise
    img = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(0.8))  # slight focus blur
    path = os.path.join(SDIR, f'{doc_id}.jpg')                     # output file
    img.save(path, quality=60)                                     # low JPEG quality, like a phone photo
    return path


def write_scans():
    """Render the five scans and save their true text (ground truth for measuring OCR)."""
    truth = []                                                     # ground-truth records
    for doc_id, lang, conf, title, text in SCANS:                  # each paper document
        render_scan(doc_id, lang, title, text)                     # image file
        truth.append({'doc_id': doc_id, 'language': lang, 'confidential': conf, 'title': title, 'text': title + '\n' + text})  # what the page says
    json.dump(truth, open(os.path.join(SDIR, 'truth.json'), 'w', encoding='utf-8'), ensure_ascii=False, indent=1)  # save


if __name__ == '__main__':
    write_meetings(); df = write_facts(); write_scans()            # build all three parts
    print(len(MEETINGS), 'meetings,', len(df), 'facts,', len(UNANSWERABLE), 'unanswerable,', len(SCANS), 'scans')  # summary
