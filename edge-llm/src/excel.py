# What it does: extracts action items with Qwen, validates them and exports them to Excel.
# What goes in: a transcript and the meeting id.
# What comes out: the valid action rows, the number rejected, and an .xlsx file.
"""S8: action items -> validated JSON -> pandas -> .xlsx (the spreadsheet output Dr. Mohanna asked for)."""
import re, json                                                    # finding and parsing the JSON object
from datetime import date                                          # checking due dates
import pandas as pd                                                # table before export
from src.llm import generate                                       # Ollama client

PROMPT = """Extract every action item from this meeting transcript.
Return ONLY a JSON object: {{"actions": [{{"owner": "...", "task": "...", "due": "YYYY-MM-DD or null"}}]}}
Write tasks in English. Use only what the transcript says; do not invent owners or dates.

Transcript:
{transcript}"""


def extract_actions(transcript, meeting_id, model='qwen2.5:7b'):
    """S8 interface: ask the model for JSON explicitly (free text does not parse reliably), then validate it."""
    m = re.search(r'\{.*\}', generate(PROMPT.format(transcript=transcript), model, fmt='json')['text'], re.S)  # the JSON object
    return validate_actions(json.loads(m.group(0)).get('actions', []) if m else [], meeting_id)  # (rows, rejected)


def valid_date(due):
    """The date as YYYY-MM-DD, or empty when missing or unparsable (never a guess)."""
    try: return date.fromisoformat(str(due or '').strip()).isoformat()  # must be a real date
    except ValueError: return ''                                   # includes '' and 'null'


def validate_actions(raw, meeting_id):
    """Keep only actions with an owner and a task; normalise due dates to YYYY-MM-DD or empty."""
    good = [{'meeting_id': meeting_id, 'owner': a['owner'].strip(), 'task': a['task'].strip(),
             'due': valid_date(a.get('due')), 'status': 'open'} for a in raw  # clean row
            if isinstance(a, dict) and str(a.get('owner', '')).strip() and str(a.get('task', '')).strip()]  # owner and task needed
    return good, len(raw) - len(good)                              # accepted rows and the rejected count


def export_actions(actions, path):
    """Write the action items to an Excel file with a bold header and readable column widths."""
    df = pd.DataFrame(actions, columns=['meeting_id', 'owner', 'task', 'due', 'status'])  # fixed column order
    with pd.ExcelWriter(path, engine='openpyxl') as xw:            # openpyxl writes .xlsx
        df.to_excel(xw, index=False, sheet_name='Action items')    # one sheet
        ws = xw.sheets['Action items']                             # the worksheet object
        for cell in ws[1]: cell.font = cell.font.copy(bold=True)   # bold header row
        for col, width in zip('ABCDE', (14, 18, 60, 12, 10)): ws.column_dimensions[col].width = width  # column widths
    return df
