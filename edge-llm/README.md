# On-Premise Edge LLM: meeting intelligence on a laptop

A meeting intelligence system that runs entirely on a laptop (transcription, OCR, cited answers, minutes, Excel export, translation, access control) and a measurement of what running it locally costs. Built to the team checklist from Dr. Mohanna's office-hours guidance.

## Run order

Copy the whole folder to Google Drive as `MyDrive/EECE490/edge-llm`, open each notebook in Colab, select a T4 GPU (Runtime > Change runtime type) and run them in order. Every notebook runs top to bottom in a fresh session and installs what it needs.

| Notebook | Stage | What it does |
|---|---|---|
| `00_setup` | 0 | Installs dependencies, starts Ollama with Qwen2.5 7B and 3B, offline check in EN/AR/FR |
| `01_corpus` | 1 | Six meetings, `facts.csv` (60 facts), 20 unanswerable questions, five scans; meeting audio by text to speech |
| `02_capture_index` | 2 | Whisper + WER, EasyOCR + CER, chunking (500/50), token counts, EDA plots |
| `03_retrieval_answering` | 3 | TF-IDF, dense (e5 + FAISS) and hybrid retrieval; grounded answer with citations |
| `04_generation` | 4 | Minutes written back into the corpus, action items to Excel, translation + chrF |
| `05_app_security` | 5 | Demo users, router, confidential SVM, Gaussian anomaly detector, access-control check, app smoke test |
| `06_evidence` | 6 | Recall@k, 5-fold CV, automated accuracy, refusal, ChatGPT comparisons, quantization sweep, router evaluation |
| `07_optional` | 7 | PCA, near-duplicate removal, K-means topics (Browse tab), MobileNetV2, QLoRA outline |
| `08_delivery` | 8 | Rebuilds `report/report.docx`, `report/report.pdf` and `report/slides.pptx` from `results/` |

For the ChatGPT comparison (E5, E6), set the key before notebook 06: `os.environ['OPENAI_API_KEY'] = '...'` in a cell, never in a committed file. For MobileNetV2, put the RVL-CDIP subset in `data/vision/rvl`.

## The app

```bash
pip install -r requirements.txt
ollama pull qwen2.5:7b && ollama pull qwen2.5:3b
streamlit run app.py --server.address 0.0.0.0
```

Open `http://<laptop-ip>:8501` from any device on the same Wi-Fi. Demo accounts (created by notebook 05, change before real use): `manager / manager123` (sees confidential chunks, audit log) and `staff / staff123`.

## Layout

```
app.py                Streamlit app (S14)
src/                  capture, retrieval, llm, router, minutes, excel, translate, security, common
eval/                 score.py (E3, E4), compare_chatgpt.py (E5, E6)
bench/                quant_sweep.py (E7)
tools/                corpus generator, OCR batch, notebook writer, report and slide builders
data/                 meetings/, scans/, raw/ (40 archive PDFs), facts.csv, unanswerable.csv, chunks.jsonl, test/
results/              one CSV per component; "pending: run in Colab" marks numbers not yet measured
report/               report.docx, report.pdf, slides.pptx, figures/
INTERFACES.md         the eight agreed function signatures and the chunk record
```

## What was measured where

Everything that needs no GPU and no model download was run with real numbers. Rows that need Qwen, Whisper, the e5 encoder, a GPU or the OpenAI API are marked `pending: run in Colab` and fill in when the notebooks run there. Some offline results use stand-in features (TF-IDF reduced with SVD instead of e5); each such row says so in its `notes` or `setting` column.
