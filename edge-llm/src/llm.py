# What it does: talks to Qwen through Ollama and builds the grounded prompt that forces citations and refusals.
# What goes in: a question, the retrieved chunks and a model name.
# What comes out: the answer, the chunk ids it cited, the latency and the tokens per second.
"""S1 and S6: Ollama client for Qwen2.5 (7B or 3B, 4-bit) and the grounded prompt with citations.
The model answers in JSON, {"answer": ..., "citations": [chunk ids]}, because asked for citations in prose
the 3B model left them out of 59 of 60 answers (citation correctness 0.0167)."""
import json, time, urllib.request                                  # JSON bodies, timing, HTTP without extra packages
from src.common import norm_text                                   # same normalization as retrieval

OLLAMA = 'http://localhost:11434'                                  # Ollama listens here on the laptop
REFUSAL = "I don't know"                                           # exact phrase to use when the answer is absent
RULES = ("Answer the question using ONLY the context below. Each passage starts with its id in square brackets.\n"
         'Reply with JSON only: {"answer": "...", "citations": ["id of every passage the answer uses"]}\n'
         f'If the context does not contain the answer, the answer is exactly "{REFUSAL}" and citations is [].\n'
         "Answer in the same language as the question. Be short.")  # the grounding rules
STYLES = {'zero-shot': '',                                         # rules only
          'few-shot': ('\n\nExample:\nContext: [docX_p1_c1] The budget is $10,000.\nQuestion: What is the budget?\n'
                       'Answer: {"answer": "$10,000", "citations": ["docX_p1_c1"]}\n\nExample:\nContext: [docY_p2_c1] '
                       f'The office opens at 9.\nQuestion: Who is the CEO?\nAnswer: {{"answer": "{REFUSAL}", "citations": []}}'),  # two worked examples
          'cot': '\nStart the JSON with a short "reasoning" field, then "answer" and "citations".'}  # reason, then answer
OLLAMA_FIELDS = ('total_duration', 'load_duration', 'prompt_eval_count', 'prompt_eval_duration', 'eval_count', 'eval_duration')  # nanoseconds and token counts


def generate(prompt, model='qwen2.5:7b', temperature=0.0, options=None, fmt=None):
    """Send one prompt to Ollama; return the text plus speed numbers reported by the server."""
    body = {'model': model, 'prompt': prompt, 'stream': False,     # one complete answer, no streaming
            'options': {'temperature': temperature, **(options or {})}, **({'format': fmt} if fmt else {})}  # 0 = repeatable; JSON or a schema
    req = urllib.request.Request(OLLAMA + '/api/generate', json.dumps(body).encode(), {'Content-Type': 'application/json'})  # POST
    t0 = time.time()                                               # start the wall clock
    r = json.loads(urllib.request.urlopen(req, timeout=600).read())  # wait for the answer
    toks, ns = r.get('eval_count', 0), r.get('eval_duration', 0)   # output tokens and nanoseconds spent on them
    return {'text': r['response'].strip(), 'latency_s': time.time() - t0, 'output_tokens': toks,
            'tokens_per_s': toks / (ns / 1e9) if ns else 0.0, 'ollama': {k: r.get(k, 0) for k in OLLAMA_FIELDS}}


def tag(c):
    """Short label for a chunk shown to people, e.g. [meeting_01:p1] or [doc03:p2]."""
    return f"[{c['doc_id']}:p{c['page']}]"                         # document and page


def grounded_prompt(question, chunks, style='zero-shot'):
    """S6: the model may only use the passages, must cite them by id and must refuse when the answer is absent."""
    context = '\n\n'.join(f"[{c['chunk_id']}] {c['text']}" for c in chunks)  # passages labelled with their ids
    return f"{RULES}{STYLES.get(style, '')}\n\nContext:\n{context}\n\nQuestion: {question}\nAnswer:"


def schema(ids):
    """JSON schema Ollama enforces while generating: citations can only be ids of passages actually given."""
    cite = {'type': 'string', 'enum': ids} if ids else {'type': 'string'}  # an empty enum is not valid JSON schema
    return {'type': 'object', 'required': ['answer', 'citations'],
            'properties': {'reasoning': {'type': 'string'}, 'answer': {'type': 'string'}, 'citations': {'type': 'array', 'items': cite}}}


def answer(question, chunks, model='qwen2.5:7b', style='zero-shot'):
    """Grounded answer from the given chunks; returns the text, the chunk ids it cited and speed numbers.
    A malformed reply is retried once; after two failures the raw text is returned as the answer."""
    ids, spent = [c['chunk_id'] for c in chunks], 0.0               # ids that may be cited; seconds over all attempts
    for attempt in (1, 2):
        out = generate(grounded_prompt(question, chunks, style), model, fmt=schema(ids))  # ask for structured output
        spent += out['latency_s']                                  # a retry costs time too
        try:
            reply = json.loads(out['text'])                        # must be a JSON object
            cited = [i for i in reply['citations'] if i in ids]    # keep only ids that were really given
            return {**out, 'latency_s': spent, 'answer': str(reply['answer']).strip(), 'citations': cited, 'attempts': attempt}
        except (ValueError, KeyError, TypeError):                  # not JSON, a key missing, or the wrong shape
            continue                                               # try once more
    return {**out, 'latency_s': spent, 'answer': out['text'], 'citations': [i for i in ids if i in out['text']], 'attempts': 0}  # 0 = fell back


def citation_correct(cited, chunks, quote):
    """True when the answer cites at least one chunk that really contains the supporting quote.
    cited is the id list from answer(); plain answer text (the older prose format) also works."""
    good = [c for c in chunks if norm_text(quote) in norm_text(c['text'])]  # chunks holding the evidence
    if isinstance(cited, str): return any(c['chunk_id'] in cited or tag(c) in cited for c in good)  # ids or tags written in the text
    return any(c['chunk_id'] in cited for c in good)               # one of the cited ids
