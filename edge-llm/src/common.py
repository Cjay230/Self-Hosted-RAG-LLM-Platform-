# What it does: helpers every module shares: folder paths, results logging, JSON lines, text normalization, token counts.
# What goes in: a file path, a text, or one measurement to record.
# What comes out: loaded rows, normalized text, a token count, or a row in results/<component>.csv.
"""Shared helpers: project paths, per-component results files, JSON lines, tokenizer, Ollama check."""
import os, json, re, unicodedata, urllib.request                   # paths, JSON, regex, Unicode, HTTP
import pandas as pd                                                # tables for results files

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # project root = parent of src/
DATA, RESULTS, LOGS = (os.path.join(ROOT, d) for d in ('data', 'results', 'logs'))  # corpus, result CSVs, audit log
TEST, FIG = os.path.join(DATA, 'test'), os.path.join(ROOT, 'report', 'figures')  # frozen test sets, report plots
for _d in (TEST, RESULTS, FIG, LOGS): os.makedirs(_d, exist_ok=True)  # create the folders on first import
COLS = ['experiment', 'setting', 'metric', 'value', 'notes']       # columns of every results/<component>.csv
PENDING = 'pending: run in Colab'                                  # note for numbers that need a GPU or a download
_ARABIC = str.maketrans('٠١٢٣٤٥٦٧٨٩' + 'إأآىة',  # Arabic-Indic digits; alef variants, alef maqsura, taa marbuta
                        '0123456789' + 'ااايه')  # 0 to 9; plain alef (three times), yaa, haa
_TOK = None                                                        # tokenizer cache, loaded once


def log_result(component, experiment, setting, metric, value, notes='', keep_existing=False):
    """Write one number to results/<component>.csv; a re-run replaces the row with the same keys."""
    path = os.path.join(RESULTS, f'{component}.csv')               # each component owns its own file
    df = pd.read_csv(path, dtype=str, keep_default_na=False) if os.path.exists(path) else pd.DataFrame(columns=COLS)  # current rows as text
    same = (df.experiment == experiment) & (df.setting == str(setting)) & (df.metric == metric)  # rows for this measurement
    if keep_existing and (df[same].value != '').any(): return      # a real number is already there: keep it
    if isinstance(value, float): value = round(value, 4)           # 4 decimals is enough for the report
    row = pd.DataFrame([[experiment, str(setting), metric, str(value), notes]], columns=COLS)  # the new row
    pd.concat([df[~same], row]).to_csv(path, index=False)          # drop the old value, add the new one, save


def log_pending(component, experiment, setting, metric):
    """Placeholder row for a number not measured yet; never overwrites a real value."""
    log_result(component, experiment, setting, metric, '', PENDING, keep_existing=True)  # empty value + pending note


def read_jsonl(path):
    """Load a .jsonl file (one JSON object per line) as a list of dicts."""
    with open(path, encoding='utf-8') as f: return [json.loads(l) for l in f if l.strip()]  # utf-8 keeps Arabic intact


def write_jsonl(path, rows):
    """Save a list of dicts as .jsonl."""
    with open(path, 'w', encoding='utf-8') as f:                   # overwrite the file
        f.writelines(json.dumps(r, ensure_ascii=False) + '\n' for r in rows)  # ensure_ascii=False keeps Arabic readable


def norm_text(t):
    """Normalization used before keyword search and answer scoring (all three languages)."""
    t = unicodedata.normalize('NFKC', str(t)).lower()              # standard characters and lowercase
    return re.sub('[ً-ْـ]', '', t).translate(_ARABIC)  # drop short vowels and tatweel, unify digits and letters


def tokenizer():
    """Qwen2.5 tokenizer, loaded once from the bundled file so it works offline."""
    global _TOK                                                    # reuse the cached tokenizer
    if _TOK is None:                                               # first call: load it
        from tokenizers import Tokenizer                           # small library that only loads tokenizers
        _TOK = Tokenizer.from_file(os.path.join(DATA, 'qwen_tokenizer.json'))  # same vocabulary as Qwen2.5
    return _TOK


def ntok(text):
    """Number of Qwen tokens in a string (what the model actually reads)."""
    return len(tokenizer().encode(text, add_special_tokens=False).ids)  # token ids without special markers


def ollama_up(url='http://localhost:11434'):
    """True when an Ollama server answers (needed by every LLM step)."""
    try: return bool(urllib.request.urlopen(url + '/api/tags', timeout=2))  # list installed models
    except Exception: return False                                 # no server: LLM cells log pending rows
