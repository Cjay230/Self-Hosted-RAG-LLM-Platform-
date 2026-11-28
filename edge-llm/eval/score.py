"""E3 and E4: automated answer scorer (no human in the loop) and refusal detection."""
import re                                                          # number and word extraction
import pandas as pd                                                # results tables
from src.common import norm_text                                   # shared normalization (Arabic letters, digits, case)

REFUSALS = ["i don't know", 'i do not know', 'je ne sais pas', 'لا أعرف', 'لا اعرف', 'not in the context',
            "n'est pas mentionn", 'غير مذكور']                     # phrases that count as a refusal, in all three languages


def numbers(text):
    """All numbers in a text as floats; handles 185,000 and 60 000 and 99.5 and Arabic-Indic digits."""
    t = norm_text(text)                                            # Arabic digits become 0 to 9
    t = re.sub(r'(?<=\d)[,   ](?=\d{3}\b)', '', t)       # remove thousands separators (comma or space)
    return [float(x) for x in re.findall(r'\d+(?:\.\d+)?', t)]     # every number left


def score_answer(pred, expected, answer_type):
    """name: the full name appears; number: a predicted number within 1% of the expected one;
    keyword: every word of the expected answer appears. Returns 1 for correct, 0 otherwise."""
    p, e = norm_text(pred), norm_text(expected)                    # normalized texts
    if answer_type == 'name':
        return int(e in p)                                         # exact name match inside the answer
    if answer_type == 'number':
        exp = numbers(expected)                                    # expected value(s)
        if not exp: return 0                                       # nothing to compare
        return int(any(abs(x - exp[0]) <= 0.01 * max(abs(exp[0]), 1e-9) for x in numbers(pred)))  # 1% tolerance
    words = [w for w in re.findall(r'\w+', e) if len(w) > 1]       # keywords of the expected answer
    return int(all(w in p for w in words))                         # all keywords present


def is_refusal(pred):
    """E4: True when the answer declines instead of inventing."""
    p = norm_text(pred)                                            # normalized answer
    return any(norm_text(r) in p for r in REFUSALS)                # any refusal phrase


def accuracy(df):
    """One accuracy figure plus one per language, from a table with pred, expected_answer, answer_type, language."""
    df = df.assign(correct=[score_answer(p, e, t) for p, e, t in zip(df.pred, df.expected_answer, df.answer_type)])  # score each row
    return df.correct.mean(), df.groupby('language').correct.mean().to_dict(), df  # overall, per language, scored table
