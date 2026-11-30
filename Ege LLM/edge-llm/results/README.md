# results — the measured numbers

**What it's for:** one spreadsheet (.csv) per part of the system, with every measured number.

**What you see when you open one (a real row from `accuracy.csv`):**
```
experiment,setting,metric,value,notes
grounded answers,qwen2.5:3b,citation correctness,0.8333,"n=60, JSON citations (chunk ids), hybrid retrieval, k=5, CPU-only, i7-13620H, 16 GB RAM"
```
Read it as: "When answering with documents (`experiment`), the 3B model (`setting`) cited the right source (`metric`) 83% of the time (`value`), on 60 questions on a laptop CPU (`notes`)."

A row with an empty value and "pending: run in Colab" hasn't been measured yet; it needs a GPU:
```
grounded answers,qwen2.5:7b,accuracy,,pending: run in Colab
```

**The code that writes each row** (in `src/common.py`):
```python
def log_result(component, key, value, notes=''):
    """Save one number. key = (experiment, setting, metric). A re-run replaces the old value."""
    experiment, setting, metric = key
    df = _read_results(component)
    same = (df.experiment == experiment) & (df.setting == str(setting)) & (df.metric == metric)
    if isinstance(value, float):
        value = round(value, 4)                                    # 4 decimals is enough for the report
    row = pd.DataFrame([[experiment, str(setting), metric, str(value), notes]], columns=COLS)
    pd.concat([df[~same], row]).to_csv(os.path.join(RESULTS, f'{component}.csv'), index=False)
```

**Example:** `log_result('accuracy', ('grounded answers', 'qwen2.5:3b', 'citation correctness'), 0.8333, 'n=60, ...')` writes the row above. Running it again replaces the old value instead of adding a duplicate.

---

## Key numbers so far (Qwen 3B on a laptop CPU)

| What | Number | File |
|---|---|---|
| Correct answers | 95% (English, Arabic and French all 95%) | `accuracy.csv` |
| Cites the right source | 83% (it was 1.7% before answers were switched to JSON) | `accuracy.csv` |
| Says "I don't know" when it should | 80% | `refusal.csv` |
| Keyword search finds the right piece in the top 3 | 98% | `retrieval.csv` |
| Time per answer | about 23 seconds | `quantization.csv` |
| Memory used | about 2.5 GB | `quantization.csv` |
| 7B on the same CPU | about 55 seconds per answer, 4.9 GB, only 16 of 20 questions finished (paged to disk) | `quantization.csv` |
| Retrieval depth k = 3 / 5 / 8 (3B) | accuracy 95% at every k; citations 70% / 70% / 50%; 9 / 17 / 29 seconds | `quantization.csv` |

---

## The raw files

The other files (`answers_*`, `refusals_*`, `checkpoint_*`, `quant_raw_*`, `ksweep_raw_k*`, `local_retrieved.json`) are the raw outputs behind these numbers, kept so they can be checked or resumed.

**Example: one line of `checkpoint_facts_qwen2.5_3b_hybrid_json.jsonl`:**
```json
{"question": "What is the approved first-year budget for Project Atlas?", "answer": "$185,000", "citations": ["meeting_01_p1_c1"], "attempts": 1, "latency_s": 17.39}
```
`attempts: 1` means the AI's JSON was valid the first time; it took 17 seconds.

`ksweep_raw_k3.jsonl`, `ksweep_raw_k5.jsonl` and `ksweep_raw_k8.jsonl` are the per-question answers of the retrieval-depth run (`python -m eval.run_local ksweep`); `Modelfile.ctx8k` is the Ollama recipe it uses, the 3B model with an 8192-token window so eight chunks fit.
