# INTERFACES

The eight function signatures agreed before writing code. Every notebook and the app call only these (plus small helpers in `src/common.py`).

| # | Function | File | Owner | Returns |
|---|---|---|---|---|
| 1 | `transcribe(audio_path, model_size='small', translate=False, speech='auto')` | `src/capture.py` | Carla | `{'text', 'language', 'segments'}` |
| 2 | `ocr_page(image_path, language='en')` | `src/capture.py` | Hadi | page text, top to bottom |
| 3 | `retrieve(query, k=5, method='hybrid', allow_confidential=True)` | `src/retrieval.py` | Carla | list of chunk records with `score`; method is `tfidf`, `dense` or `hybrid` |
| 4 | `answer(question, chunks, model='qwen2.5:7b', style='zero-shot')` | `src/llm.py` | Hadi | `{'answer', 'citations', 'latency_s', 'tokens_per_s', 'output_tokens'}` |
| 5 | `generate_minutes(transcript, meeting_id, date=None, model='qwen2.5:7b')` | `src/minutes.py` | Hadi | `{'attendees', 'agenda', 'decisions', 'action_items', 'open_questions', 'meeting_id', 'date'}` |
| 6 | `extract_actions(transcript, meeting_id, model='qwen2.5:7b')` | `src/excel.py` | Hadi | `(rows, rejected_count)`; rows go to `export_actions(rows, path)` -> .xlsx |
| 7 | `translate(text, target, model='qwen2.5:7b')` | `src/translate.py` | Hadi | `{'original', 'target', 'translation', 'latency_s'}` |
| 8 | `is_confidential(text)` | `src/security.py` | Carla | `True` / `False` (linear SVM, recall-oriented threshold) |

Supporting calls: `route(query)` in `src/router.py` -> `(query_type, ollama_model)`; `rule_hit(query, role)` and `GaussianDetector` in `src/security.py`; `authenticate(user, password)`, `new_session(user, role)`, `audit(who, action, query, outcome)` in `src/accounts.py`; `record(doc_id, k, text, meta)` and `chunk_text(text)` in `src/chunking.py`; `extract_plan(transcript, meeting_id, day)`, `load_items(user)`, `add_items(user, tasks, events)` and `to_ics(items)` in `src/planner.py`; `to_pdf(minutes)` in `src/minutes.py`.

## Chunk record

```json
{"doc_id": "meeting_01", "source_type": "meeting", "date": "2026-10-05", "language": "en",
 "speaker": "Lina Saab, Rania Haddad", "text": "...", "confidential": false,
 "chunk_id": "meeting_01_p1_c1", "page": 1, "doc_type": "meeting", "n_tokens": 312}
```

`source_type` is `document`, `meeting`, `scan` or `minutes`. `chunk_id` and `page` are extra fields used for `[doc:page]` citations and for linking questions to their source.

## Results

Every component writes its own file, `results/<component>.csv`, through `log_result(component, (experiment, setting, metric), value, notes)`, with columns `experiment, setting, metric, value, notes`. Rows that need a GPU or a model download carry the note `pending: run in Colab`.
