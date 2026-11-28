# What it does: translates between English, Arabic and French with Qwen and scores translations.
# What goes in: a text and a target language; or translations with their references.
# What comes out: the original next to its translation; or a chrF score from 0 to 100.
"""S9: translation across English, Arabic and French with the original kept alongside, and chrF scoring (E10)."""
from src.llm import generate                                       # Ollama client

NAMES = {'en': 'English', 'ar': 'Arabic', 'fr': 'French'}          # language codes used across the project


def translate(text, target, model='qwen2.5:7b'):
    """S9 interface: return the original next to its translation into the target language."""
    out = generate(f"Translate the text into {NAMES[target]}. Keep names, numbers and dates unchanged. "
                   f"Return only the translation.\n\nText:\n{text}", model)  # plain translation instruction
    return {'original': text, 'target': target, 'translation': out['text'], 'latency_s': out['latency_s']}


def chrf(hypotheses, references):
    """chrF: character n-gram overlap with the reference (0 to 100); robust for Arabic morphology."""
    from sacrebleu.metrics import CHRF                             # standard implementation
    return CHRF().corpus_score(hypotheses, [references]).score     # one corpus-level score
