# Meeting intelligence on a laptop (EECE 490)

A meeting assistant that runs **entirely on a laptop**. Nothing is sent to the internet.

**What it can do:**
- turn meeting recordings into text, including Lebanese Arabic mixed with English
- read photographed pages and scanned PDFs
- answer questions about the company's documents, and show which document each answer came from
- write meeting minutes (on screen, as PDF or Markdown) and put the tasks in an Excel file
- keep a to-do list and calendar of the tasks and dates found in meetings, exportable to Outlook, Google or Apple Calendar (.ics)
- translate between English, Arabic and French
- hide confidential documents from staff, while managers see everything

**Example of the whole thing working:**
1. You ask: *What is the approved first-year budget for Project Atlas?*
2. Search finds the piece of meeting 1 where Rania says "The approved budget for Atlas is $185,000 for the first year."
3. Qwen answers **$185,000** and the app shows the badge `meeting_01 · p1`, so you know where it came from.

---

## The AI and machine-learning pieces, and what each one really is

| Piece | What it does | Algorithm / model | Type | Trained here or downloaded? |
|---|---|---|---|---|
| Qwen2.5 7B and 3B | writes answers, minutes, task lists, translations | large language model (transformer), run by Ollama, compressed to 4 bits | pretrained, used as is | downloaded |
| Whisper | speech → text | speech-recognition transformer (OpenAI) | pretrained, used as is | downloaded |
| EasyOCR | photo of a page → text | text detector + recogniser (neural networks) | pretrained, used as is | downloaded |
| e5 (multilingual-e5-small) | turns text into meaning vectors for search | sentence-embedding transformer | pretrained, used as is | downloaded |
| Keyword search | finds pieces sharing the question's words | TF-IDF + cosine similarity | no learning (counting) | — |
| Meaning search | finds pieces with the same meaning, even in another language | e5 vectors + FAISS nearest-neighbour search | uses the pretrained e5 | — |
| Router | picks the 3B or the 7B model | logistic regression | **supervised** | trained here (notebook 05) |
| Confidential detector | flags confidential text | linear SVM | **supervised** | trained here (notebook 05) |
| Strange-question detector | flags possible attacks | Gaussian density model | **unsupervised** + supervised cut-off | trained here (notebook 05) |
| Topics | groups documents into themes | K-means clustering on TF-IDF | **unsupervised** | computed live in the app |
| Security rules | block "ignore your instructions"-style questions | regular expressions (fixed patterns) | no learning | — |

No reinforcement learning is used anywhere.

---

## How to run it

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
brew install ffmpeg
ollama pull qwen2.5:7b
ollama pull qwen2.5:3b
python -m streamlit run app.py --server.address 0.0.0.0
```

**What each line does:**
- **lines 1-2:** make a private Python sandbox for this project and step into it
- **line 3:** install the Python libraries
- **line 4:** install ffmpeg, which Whisper needs to open audio files
- **lines 5-6:** download the two AI models (about 7 GB in total)
- **line 7:** start the app

Then open **http://localhost:8501**.
- Log in with `manager` / `manager123` or `staff` / `staff123`.
- The **Ollama** app must be open, or the AI can't answer.

---

## app.py — starts the app

**What it's for:** the login screen and the left navigation pane (Carla's design: product name, profile chip, WORKSPACE buttons, STATUS block, log out). Every page itself lives in `ui/`. The look comes from `.streamlit/config.toml` (violet theme) and the small CSS block in `app.py` (banner, cards, activity feed).

**The menu (key → name, Material icon, heading colour, caption):**
```python
PAGES = {'home': ('Home', 'home', 'violet', ''),
         'ask': ('Ask', 'forum', 'violet', ''),
         'meet': ('Meetings', 'groups', 'orange', '...'),
         'todo': ('To-do list', 'checklist', 'violet', ''),
         'cal': ('Calendar', 'calendar_month', 'blue', ''),
         'docs': ('Documents', 'description', 'blue', '...'),
         'admin': ('Account and admin', 'shield_person', 'gray', '')}
```

**The code that keeps you logged in after a reload:**
```python
def restore_login():
    found = accounts.session_user(st.query_params.get('s'))
    if 'role' not in S and found:
        S.user, S.role = found
        S.token = st.query_params.get('s')
```

**Example:** after logging in, the address looks like `localhost:8501/?s=Xq3v...&page=ask`. Press reload: `s` logs you back in, and `page=ask` opens the Ask page again.

**The code that runs the page you picked:**
```python
SECTIONS = {'home': home.page, 'ask': lambda: ask.page(S.method), 'meet': meetings.page, 'todo': todo.page,
            'cal': agenda.page, 'docs': documents.page, 'admin': admin.page}
SECTIONS[page]()
```

---

## The folders

| Folder | What it's for | Example inside |
|---|---|---|
| `ui/` | the pages of the app | `ask.py` draws the chat |
| `src/` | the engine that does the real work | `retrieval.py` finds the 5 best pieces |
| `data/` | company documents, meetings, scans, test questions, your files | `meetings/meeting_01.txt` |
| `models_small/` | login accounts and three small trained models | `users.json` |
| `notebooks/` | Colab notebooks that built the data and ran the experiments | `05_app_security.ipynb` |
| `report/` | the report, slides and figures | `slides.pptx` |
| `logs/` | who logged in and what they asked | `audit.csv` |
| `eval/` | scripts that grade the AI's answers and run the measurements | `run_local.py answers` measured 95% accuracy |
| `bench/` | a speed test for different AI model sizes (needs an NVIDIA GPU) | 3B vs 7B, 4-bit vs 8-bit |
| `tools/` | one-time builders: the sample data, notebooks, report and slides | `build_slides.js` made `slides.pptx` |
| `results/` | every measured number, one spreadsheet per part of the system | `accuracy.csv`: 95% accuracy |
| `.streamlit/` | the app's colours and settings | `config.toml` |

**The files at the top:**
- `requirements.txt`: the Python libraries, e.g. `streamlit`, `openai-whisper`, `easyocr`
- `INTERFACES.md`: the 8 main functions the team agreed on, e.g. `translate(text, target)`
- `CLAUDE.md`: the coding rules, e.g. "a function stays under 30 lines"

Every folder has its own README like this one.
