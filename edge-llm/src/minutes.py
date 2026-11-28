# What it does: writes structured meeting minutes with Qwen and stores them as searchable chunks.
# What goes in: a transcript, the meeting id and its date.
# What comes out: a dict of attendees, agenda, decisions, actions and open questions; Markdown; a row in data/minutes.jsonl.
"""S7: meeting minutes written automatically, then added back into chunks so they become searchable."""
import os, json, re                                                # paths, JSON parsing, finding the JSON block
from src.common import DATA, read_jsonl, write_jsonl               # shared helpers
from src.capture import record                                     # same chunk format as everything else
from src.llm import generate                                       # Ollama client

KEYS = ['attendees', 'agenda', 'decisions', 'action_items', 'open_questions']  # sections every set of minutes must have

PROMPT = """You write meeting minutes. Read the transcript and return ONLY a JSON object with these keys:
"attendees": list of names,
"agenda": list of topics discussed,
"decisions": list of decisions taken,
"action_items": list of objects {{"owner": name, "task": what, "due": date or null}},
"open_questions": list of unresolved points.
Write the minutes in English even if the meeting mixes Arabic or French. Use only facts from the transcript.

Transcript:
{transcript}"""


def parse_json(text):
    """Take the first {...} block from a model reply and parse it (models sometimes add words around JSON)."""
    m = re.search(r'\{.*\}', text, re.S)                           # outermost braces, across lines
    if not m: raise ValueError('no JSON object in the reply')      # nothing parsable
    return json.loads(m.group(0))                                  # Python dict


def validate_minutes(m):
    """Fill missing sections with empty lists and keep only well-formed action items."""
    out = {k: m.get(k) or [] for k in KEYS}                        # every key present, empty when missing
    out['action_items'] = [a for a in out['action_items'] if isinstance(a, dict) and a.get('owner') and a.get('task')]  # owner and task needed
    return out


def generate_minutes(transcript, meeting_id, date=None, model='qwen2.5:7b'):
    """S7 interface: transcript in, structured minutes out (attendees, agenda, decisions, actions, open questions)."""
    reply = generate(PROMPT.format(transcript=transcript), model, fmt='json')  # ask for strict JSON
    return {**validate_minutes(parse_json(reply['text'])), 'meeting_id': meeting_id, 'date': date}  # checked, with its meeting


def to_markdown(m):
    """Human-readable minutes for the app and for the index."""
    lines = [f"Minutes of {m['meeting_id']} ({m.get('date') or 'no date'})", 'Attendees: ' + ', '.join(m['attendees'])]  # heading
    for key in ('agenda', 'decisions', 'open_questions'):          # bulleted sections
        lines += [key.replace('_', ' ').capitalize() + ':'] + [f'- {x}' for x in m[key]]  # title, then one bullet per item
    return '\n'.join(lines + ['Action items:'] + [f"- {a['owner']}: {a['task']} (due {a.get('due') or 'not set'})" for a in m['action_items']])


def add_minutes_to_corpus(m, confidential=False):
    """Write the minutes into data/minutes.jsonl as chunk records (source_type = minutes), replacing older ones."""
    path, doc_id = os.path.join(DATA, 'minutes.jsonl'), m['meeting_id'] + '_minutes'  # store merged by build_chunks
    old = read_jsonl(path) if os.path.exists(path) else []         # minutes saved so far
    new = record(doc_id, 1, 1, 'minutes', m.get('date'), 'en', ', '.join(m['attendees']), to_markdown(m), confidential, 'minutes')  # one chunk
    write_jsonl(path, [r for r in old if r['doc_id'] != doc_id] + [new])  # drop the older version, add this one
    return new
