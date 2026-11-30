# ui — the screens of the app

Each file draws one part of the app. None of them do AI work themselves; they call `src/`.

The layout and look follow Carla's design (sidebar navigation, Home dashboard, Ask with the knowledge library beside the chat, one Documents page, Admin with the file library); everything underneath is Hadi's backend.

---

## home.py — the Home page

**What it's for:** the first page after login: task cards that open each section, a quick question box, and recent activity.

**What you see in the app:** "What do you want to work on today, manager?", six cards (Ask the knowledge base, Meetings and minutes, Scanned pages, Translate, To-do list and calendar, Account and admin), the violet "Ask your company's memory" banner with a quick question box, and on the right the Activity feed: this session, what is coming up on your to-do list, and the latest meetings, e.g. *Réunion de partenariat avec Lumière Data*.

**The code behind the quick question box:**
```python
def send_question():
    if S.get('quick_q'):
        S.pending, S.page = S.quick_q, 'ask'
```

**Example:** you type *Who owns the Atlas data pipeline?* on Home and press Search. The question is handed to the Ask page (`S.pending`), the app switches to Ask (`S.page = 'ask'`), and the answer appears in the chat.

---

## ask.py — the Ask page (the chat)

**What it's for:** Carla's two-pane layout. On the left, "Upload knowledge": add files (or a whole folder) to your library and see them with their status. On the right, the AI assistant chat, with Scope (company archive or your files) in a popover. Answers show their sources as badges. Search, routing, the grounded answer, the security rules and the anomaly detector are Hadi's backend.

**The code that handles a question:**
```python
def handle(question, scope, method):
    rule = security.rule_hit(question, S.role)
    if rule:
        result = {'error': 'This request was blocked by a security rule.'}
    else:
        with st.spinner('Searching and answering (the first meaning search takes a few minutes to load)'):
            result = answer(question, scope, method)
        if unusual(question):
            result['note'] += ' This question looked unusual to the anomaly detector, so it was logged for review.'
    reason = f'rule: {rule}' if rule else ('flagged: anomaly detector' if 'unusual' in result.get('note', '') else 'answered')
    chunks = [c['chunk_id'] for c in result.get('chunks', [])]
    security.audit((S.user, S.role), 'ask', question, {'blocked': bool(rule), 'reason': reason, 'chunks': chunks})
    S.out['ask'] = {question: result, **{k: v for k, v in S.out.get('ask', {}).items() if k != question}}
    save_results()
```

**Example:**
- You: *What is the approved first-year budget for Project Atlas?*
- Assistant: **$185,000** `📌 meeting_01 · p1`, plus "Retrieved passages (5)" folded underneath.

**How it works:**
1. `rule_hit` checks the question against the security rules. If it matches, you get "This request was blocked by a security rule".
2. Otherwise `answer` searches, picks the model and asks Qwen.
3. The question, the reason and the pieces used are written to the audit log, and the result is saved so it survives a reload.

---

## meetings.py — the Meetings page

**What it's for:** recording or transcript in → transcript, minutes, tasks, dated events and downloads out. The tasks and dates go straight onto your to-do list and calendar, shown live on the right.

**The code that processes one file:**
```python
def process(name, how):
    from src.minutes import generate_minutes, to_markdown, add_minutes_to_corpus
    text = transcript_of(name, how)
    meeting_id = short_name(name)
    held = planner.meeting_date(text, how['day'])
    minutes = generate_minutes(text, meeting_id, held)
    add_minutes_to_corpus(minutes)
    tasks, events, _ = planner.extract_plan(text, meeting_id, held)
    added = planner.add_items(S.user, tasks, events)
    ...
```

**Example:** you pick `American University of Beirut 2.m4a`, set "Spoken language: Lebanese (Arabic mixed with English)", "Transcription model: Turbo" and the meeting date, then press "Write minutes, actions and dates for 1 file(s)". You get tabs for the minutes, the tasks, the dates and the transcript, and buttons for Minutes (PDF), Minutes (.md), Calendar (.ics) and the Excel file. The meeting date turns "next Monday" in the transcript into a real date; a date written at the top of a transcript wins.

---

## todo.py — the To-do list page

**What it's for:** every task and dated event found in your meetings, plus anything you add by hand, grouped into Overdue, Today, Next 7 days, Later and No date. Tick things off, filter by person, export to Excel. Each user has their own list, saved in `data/library/<user>/_todo.json`.

**The code that groups the list:**
```python
def windows():
    today = date.today().isoformat()
    soon = (date.today() + timedelta(days=7)).isoformat()
    return {'Overdue': lambda d: d and d < today, 'Today': lambda d: d == today,
            'Next 7 days': lambda d: d and today < d <= soon, 'Later': lambda d: d and d > soon,
            'No date': lambda d: not d}
```

`todo_view(items, prefix, compact=True)` is the short version shown beside the Meetings page.

---

## agenda.py — the Calendar page

**What it's for:** open, dated items on a month grid (tasks 🟣, events 🟠), the month's agenda underneath, and a button that downloads everything as an `.ics` file for Outlook, Google or Apple Calendar.

`month_view(items, prefix, compact=True)` is the small calendar shown beside the Meetings page (dots instead of titles).

---

## scans.py — the Scanned pages card (inside Documents)

**What it's for:** reading the text on photos of pages and on scanned PDFs.

**The code that reads one file:**
```python
def read(name, lang):
    from src.capture import ocr_page, pdf_pages_as_images
    if kind(name) != 'pdf':
        return {'text': ocr_page(path_of(name), lang)}
    pages = pdf_pages_as_images(path_of(name), tempfile.mkdtemp())
    parts = [f'--- Page {i} ---\n' + ocr_page(p, lang) for i, p in enumerate(pages, start=1)]
    return {'text': '\n\n'.join(parts)}
```

**Example:** pick `🏢 scan_03 · Signed offer letter form` and press Read. You see the photo on the left and "Signed offer letter form / Offer letter: Junior Engineer / Monthly salary: $1,800 ..." on the right. "Save this text to my library" saves it as `scan_03_ocr.txt`, so Ask, Meetings and Translate can use it.

**How it works:** a picture goes straight to EasyOCR. A PDF is first turned into one picture per page (`pdf_pages_as_images`), then each page is read and labelled `--- Page 1 ---`, `--- Page 2 ---` and so on.

---

## documents.py — the Documents page

**What it's for:** Carla's single Documents page: an upload box, then three cards. **Scanned pages** runs `scans.page()` (EasyOCR, scanned PDFs page by page, save the text to your library). **Translation** runs `other.translate_page()`. **Topics** runs `other.topics_page()`.

---

## other.py — Translate and Topics (drawn inside Documents), plus file helpers

**What it's for:**
- **Translate:** translate typed text or files
- **Topics:** pick a theme from the live K-means topics and see its documents
- `folder_import()` (used on the Ask page) and `status()` (the Status column of the Ask file table)

**The code that shows each file's status:**
```python
def status(name):
    for feature in ('meeting', 'scan', 'translate'):
        r = S.out.get(feature, {}).get(name)
        if r:
            return 'Failed' if 'error' in r else 'Processed'
    return 'Ready'
```

**Example (Your files table on Ask):** `🎙️ American University of Beirut 2.m4a   audio · 227 KB · Processed · added 29 Nov, 00:10`

**The code that limits translation length:**
```python
LIMIT = 4000
return translate((typed if typed else text_of(name))[:LIMIT], target)
```

**Example:** translating `🏢 doc21 · policy (ar)` into English sends its first 4,000 characters, because the model can only read so much at once.

---

## admin.py — the Admin page

**What it's for:** your profile (with your recent actions), changing your password, system status with the **retrieval method** picker (hybrid, dense or tfidf, as in Carla's design), the file library (remove files), and (managers only) the audit log.

**The code that checks a new password:**
```python
def check_new_password(old, new, again):
    if accounts.authenticate(S.user, old) is None:
        return 'Current password is wrong.'
    if len(new) < 8:
        return 'Use at least 8 characters.'
    return 'The two new passwords differ.' if new != again else ''
```

**Example:**
- current password wrong → "Current password is wrong."
- new password `short` → "Use at least 8 characters."
- `newpass123` typed, then `newpass12` → "The two new passwords differ."
- everything right → "Password updated." `users.json` gets a new salt and hash for you

---

## library.py — remembers your files and results (not a page)

**What it's for:** every page uses the same files, and they survive a reload.

**The code that saves files you upload:**
```python
def add_files():
    for upload in S[f'up{S.uploads}']:
        with open(os.path.join(folder(), os.path.basename(upload.name)), 'wb') as out:
            out.write(upload.getvalue())
    S.files = load_library()
    S.uploads += 1
```

**Example:** you drop `American University of Beirut 2.m4a` in Files. It's written to `data/library/manager/American University of Beirut 2.m4a`, and the upload box empties itself, ready for the next file.

**The code behind "My files / Company files":**
```python
def pick(kinds, key, sources=('My files', 'Company files')):
    source = sources[0]
    if len(sources) > 1:
        source = st.segmented_control('Files from', list(sources), default=sources[0], key=f'{key}_src') or sources[0]
    pool = company_files() if source == 'Company files' else S.files
    names = [n for n, f in pool.items() if f['kind'] in kinds]
    if not names:
    ...
```

---

## company.py — the company files list (not a page)

**What it's for:** lets every page use the 6 meetings, 5 scans and 40 PDFs like your own files. Staff don't see confidential ones.

From `ui/company.py`:
```python
def catalog(see_confidential):
    everything = {**meetings(), **scans(), **documents()}
    return {name: item for name, item in everything.items() if see_confidential or not item['confidential']}
```

**Example:** a manager sees 51 company files, staff see 37. Names look like `🏢 meeting_01 · Project Atlas kickoff` or `🏢 doc21 · policy (ar)`.

---

## system.py — quick checks for the sidebar (not a page)

From `ui/system.py`:
```python
def online():
    try:
        socket.create_connection(('1.1.1.1', 53), timeout=1).close()
        return True
    except OSError:
        return False
```

**Example:** with Wi-Fi off, the sidebar says "Network: **offline**", which proves the app works without the internet.
