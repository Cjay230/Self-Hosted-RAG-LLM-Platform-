"""E5 and E6: ChatGPT comparison. A = question only (no context); B = the same retrieved chunks the local model saw.
All 60 are sent: the meetings are invented and the archive is public documents. The key comes from the OPENAI_API_KEY environment variable."""
import os, time                                                    # reading the key, pacing requests
from src.llm import grounded_prompt                                # identical prompt for B, so only the model differs


def ask_openai(prompt, model='gpt-4o-mini'):
    """One ChatGPT call; the API key is read from the environment and never written in code."""
    from openai import OpenAI                                      # official client (pip install openai)
    client = OpenAI(api_key=os.environ['OPENAI_API_KEY'])          # fails clearly when the key is not set
    r = client.chat.completions.create(model=model, temperature=0,
                                       messages=[{'role': 'user', 'content': prompt}])  # deterministic answer
    return r.choices[0].message.content.strip()                    # answer text


def run_comparison(facts, retrieve_fn, model='gpt-4o-mini', k=5):
    """Return one row per fact with the no-context answer (E5) and the same-chunks answer (E6)."""
    rows = []                                                      # results
    for _, f in facts.iterrows():                                  # each of the 60 questions
        chunks = retrieve_fn(f.question, k)                        # the exact chunks given to the local model
        a = ask_openai(f.question, model)                          # E5: no context at all
        b = ask_openai(grounded_prompt(f.question, chunks), model) # E6: same context, same instructions
        rows.append({'id': f.id, 'language': f.language, 'expected_answer': f.expected_answer,
                     'answer_type': f.answer_type, 'no_context': a, 'same_chunks': b})  # keep both answers
        time.sleep(0.5)                                            # stay under the rate limit
    return rows
