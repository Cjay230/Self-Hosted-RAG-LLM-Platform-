# Self-Hosted RAG LLM Platform

**A meeting and document workspace that runs entirely on your own machine.** Not a local chat
window: you give it recordings, scanned paper and documents, and it turns them into minutes,
action items, calendar entries, translations and answers you can check against the source.

No network call is made at any stage. Nothing leaves the laptop.

Built for EECE 490 (Introduction to Machine Learning), Maroun Semaan Faculty of Engineering and
Architecture, American University of Beirut.

---

## What it does

### Meetings become minutes, tasks and dates

Upload a recording or paste a transcript. Whisper transcribes it, with a **Lebanese mode** that
expects Arabic mixed with English and keeps the English words in English. Three model sizes are
selectable, and the speech can optionally be translated into English on the way through.

From that transcript the system produces:

* **Minutes**: attendees, agenda, decisions, action items and open questions.
* **Action items** with an owner, a task and a due date, exported as an Excel file. An item with
  no named owner is dropped rather than guessed at, so the sheet never invents who is responsible.
* **Dates**, resolved properly. "Tomorrow" and "next Monday" are turned into real dates using the
  meeting date, and a date written in the transcript itself wins over the inferred one.

The minutes are then written back into the searchable collection, so last month's meeting is
answerable in the Ask tab the next time the index is built.

### A to-do list and a calendar, inside the app

Tasks and dates found in meetings land in a to-do list, alongside anything added by hand. The
list is grouped into **Overdue, Today, Next 7 days, Later and No date**, with tick boxes that
persist per user.

The calendar shows open dated items on a month grid and exports a standard **`.ics` file** that
Apple Calendar, Google Calendar or Outlook will import. The export is generated locally; the
calendar is never contacted.

### Scanned paper becomes text

Photographed or scanned pages, including scanned PDFs, are read with EasyOCR in English, Arabic
or French, and the extracted text joins the rest of the collection.

### Translation

Any text, or an extracted document, translated between English, Arabic and French by the local
model. Names, numbers and dates are preserved.

### Topics

K-means over whole documents groups the collection into themes, each named after its most
distinctive words, so the archive can be browsed without knowing what to search for.

### Ask, answered only from your own documents

Questions are answered from the retrieved passages and nothing else. **Every answer names the
passage it came from**, so it can be checked. When the documents do not contain the answer, the
system is built to say so instead of inventing one.

Retrieval runs two indexes over the same passages: one on the words they contain, one on a
multilingual meaning vector. Their scores are rescaled and averaged, which keeps exact matching
on rare terms while still finding an Arabic passage from an English question.

### Roles and confidentiality

Accounts are **staff** or **manager**. A linear support vector machine predicts whether a passage
is confidential, and restricted passages are removed before retrieval returns, so they never
reach the model. Passwords are stored only as salted hashes. A prompt-injection guard screens
incoming questions.

---

## Measured results

The project is evaluated rather than demonstrated. Numbers below come from 60 questions with
known answers (20 English, 20 Arabic, 20 French) over 678 passages, plus 20 questions whose
answers are deliberately absent.

| What was measured | Result |
|---|---|
| Answer accuracy, Qwen2.5 3B, offline | **0.95** |
| Answer accuracy, Qwen2.5 7B, offline | **0.983** |
| GPT-4o-mini given the question alone | 0.10 |
| GPT-4o-mini given the same retrieved passages | 0.967 |
| Retrieval, Recall@5 | 1.00 lexical, 0.98 hybrid |
| Answers naming the correct source passage | 0.83 |
| Refusal on unanswerable questions | 0.80 |
| Confidential passages leaked to a staff account | **0** |
| Time per answer, CPU only, k = 5 | 17.0 s |

The headline finding: a commercial cloud model scores **0.10** on these questions without the
documents and **0.967** with them. Almost all of the answer quality comes from retrieval, not
from model size, which is why a 3 billion parameter model running offline lands within one
question in sixty of it.

---

## How it fits together

```
recordings ──► Whisper ──┐
scanned pages ─► EasyOCR ─┼─► split into passages ──► two indexes: TF-IDF + multilingual E5
documents ───────────────┘                                      │
                                                                ▼
                        confidentiality SVM ─────────► hybrid search, top k passages
                                                                │
                                                                ▼
                                             Qwen2.5 at 4-bit, answers only from those passages
                                                                │
                              ┌─────────────────────────────────┼─────────────────────────┐
                              ▼                                 ▼                         ▼
                    answer + its source              minutes, tasks, .ics          translation
```

* **Speech to text:** faster-whisper at 8-bit, so it runs without a graphics card.
* **Optical character recognition:** EasyOCR, with scanned-PDF support.
* **Retrieval:** scikit-learn TF-IDF and `intfloat/multilingual-e5-small` vectors in a FAISS index.
* **Language model:** Qwen2.5 (3B and 7B) at 4-bit, served locally through Ollama.
* **Classifiers:** a linear SVM for confidentiality, logistic regression for question routing, and
  a Gaussian anomaly detector for prompt injection.
* **Interface:** Streamlit, running in a browser on the same machine.

---

## Running it

```bash
# 1. a local model server
#    install Ollama from https://ollama.com, then:
ollama pull qwen2.5:3b

# 2. the Python side
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt

# 3. build the index over the sample collection
python -c "from src.chunking import build; build()"

# 4. start the app
streamlit run app.py
```

Everything then runs at `localhost`. The first run downloads the embedding and speech models;
after that the machine can be taken off the network entirely.

## Repository layout

| Path | Contents |
|---|---|
| `app.py`, `ui/` | the Streamlit application, one module per page |
| `src/` | capture, chunking, retrieval, llm, planner, minutes, excel, translate, security, topics |
| `eval/`, `bench/` | the evaluation harness and the precision and placement sweep |
| `notebooks/` | the project worked through end to end, in order |
| `data/` | sample collection, meetings, scans and the question set with known answers |
| `results/` | every measurement, one CSV per experiment |
| `report/` | the written report and its figures |

## Authors

Carla Jaffal and Hadi Shmaissani. EECE 490, American University of Beirut.
