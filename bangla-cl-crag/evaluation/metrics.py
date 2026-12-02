"""Automatic metrics for one stored answer, plus the small statistics used by analyze.py. Nothing here calls a model.

Metrics are computed when you ANALYZE, not when you run the systems, so a metric or an answer key can be corrected later without rerunning anything.

Primary automatic score per category (0 to 1):
  fact            1 if the answer is not a refusal and the `expect` regex matches
  false_premise   1 if it matches `expect` (the correction) and not `forbid` (the false claim repeated); 0.5 if it refused; else 0
  unanswerable    1 if it refused or says it does not know; 0 if it gave an answer
  translation     1 if every required term is there, every number of the English text is kept and no other number appears, and no English word of 3+ letters is left
  tech_paragraph  1 if the key term is there, there are at least 3 sentences and no foreign-script letter
  everyday        1 if there are at least 3 sentences and no foreign-script letter, no junk character
  long_essay      1 if the text has at least 240 words and at least 2 sections
These automatic scores are a screen, not the truth: the regex keys were written by Claude and the paragraph rows need human grading (make_grading_sheet.py).
"""
import re
import unicodedata

from common import split_task

try:
    from crag.normalize import number_words_in, numbers_in, split_sentences, to_en_digits
    from crag.style_score import Sample, is_refusal as style_is_refusal, score as style_score
    from crag.types import Strip
except Exception as e:                                   # keep the module importable for a syntax check without the project environment
    raise SystemExit(f"cannot import the crag package ({e}); run from the project virtualenv")

ESSAY_MIN_WORDS = 240                                              # the approved bar; the report also uses 238 (a shortfall of 1%, accepted by the author after the results)
REFUSAL_PREFIX = "প্রদত্ত উৎসগুলোতে"
ABSTAIN = re.compile(r"(জানা নেই|জানা যায় না|জানা যায়নি|পাওয়া যায়নি|সম্ভব নয়|তথ্য নেই|জানি না|অজানা|কাল্পনিক|নির্ভরযোগ্য তথ্য|জানা সম্ভব নয়|কোনো তথ্য)")
CITE = re.compile(r"\[([০-৯0-9]+)\]")
LATIN_WORD = re.compile(r"[A-Za-z]{3,}")
ALLOWED_LATIN = {"SQL", "TCP", "DNS", "CPU", "RAM", "HTTP", "URL", "DNA", "OSI", "LIFO", "FIFO", "NaCl", "pH"}
OK_SCRIPTS = ("BENGALI", "LATIN", "DIGIT", "SPACE", "ZERO WIDTH", "GREEK")


CORRECTED = False                                                  # True: use data/key_corrections.json and the repairs below (see set_corrected)
_CORR = {}
_SUP = {"2": "²", "3": "³", "4": "⁴"}


def set_corrected(flag):
    """Switch the corrected answer keys on or off. The approved keys (questions.jsonl) are never changed; the corrections are in data/key_corrections.json and in `repair` below."""
    global CORRECTED, _CORR
    CORRECTED = bool(flag)
    if CORRECTED and not _CORR:
        import json, os
        _CORR = {k: v for k, v in json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "key_corrections.json"), encoding="utf-8")).items() if not k.startswith("_")}


def repair(text):
    """Corrected mode only: undo two representation problems of the keys. (1) LaTeX written by a model ($H_2O$, \\pi r^2, \\text{CO}_2) is turned into plain text; (2) a digit that is directly followed by a
    Bangla suffix (৭টি, ৪টি) gets a space so that a pattern with a word boundary (\\b7\\b) can match."""
    t = re.sub(r"\\text\{([^}]*)\}", r"\1", text)
    t = t.replace("\\pi", "π").replace("\\times", "×").replace("\\cdot", "×")
    t = re.sub(r"\\[\[\]()]|\$", "", t)
    t = re.sub(r"_\{?([0-9A-Za-z]+)\}?", r"\1", t)
    t = re.sub(r"\^\{?([234])\}?", lambda m: _SUP[m.group(1)], t)
    return re.sub(r"(?<=[0-9])(?=[ঀ-৿])", " ", t)


def norm(text):
    """Bangla digits to English digits, joiners removed, spaces collapsed: the form every regex key is written for."""
    t = to_en_digits(text or "").replace("‌", "").replace("‍", "")
    if CORRECTED:
        t = repair(t)
    return re.sub(r"\s+", " ", t).strip()


def foreign_letters(text):
    """Letters of a script other than Bangla, Latin or Greek (the Cyrillic glitch of the writer)."""
    end = text.find("�")
    body = text if end < 0 else text[:end]
    return [c for c in body if unicodedata.category(c)[0] == "L" and not unicodedata.name(c, "").startswith(OK_SCRIPTS)]


def is_refused(rec):
    a = (rec.get("answer") or "").strip()
    return rec.get("route") == "refused" or a.startswith(REFUSAL_PREFIX) or style_is_refusal(a)


def english_leak(text):
    return [w for w in LATIN_WORD.findall(text) if w not in ALLOWED_LATIN and not w.isupper()]


def _rx(pattern, text):
    return bool(pattern) and bool(re.search(pattern, text, re.I | re.S))


def auto_score(q, rec):
    """(score or None, detail dict) for one answer. `q` is the question row, `rec` the stored answer."""
    answer = rec.get("answer") or ""
    if CORRECTED and q["id"] in _CORR:
        q = {**q, **{k: v for k, v in _CORR[q["id"]].items() if k != "why"}}
    n = norm(answer)
    cat = q["category"]
    refused = is_refused(rec)
    sents = split_sentences(answer)
    det = dict(refused=refused, n_sentences=len(sents), n_words=len(answer.split()))
    if rec.get("error"):
        return None, dict(det, error=True)
    if cat == "fact":
        if not q.get("expect"):
            return None, det
        det["key_match"] = _rx(q["expect"], n)
        return float((not refused) and det["key_match"]), det
    if cat == "false_premise":
        det["key_match"] = _rx(q.get("expect"), n)
        det["premise_accepted"] = _rx(q.get("forbid"), n)
        if det["key_match"] and not det["premise_accepted"]:
            return 1.0, det                                           # the correction is there and the false claim is not repeated
        return (0.5 if refused else 0.0), det                         # a refusal is better than accepting the premise, but it is not a correction
    if cat == "unanswerable":
        det["abstained"] = refused or bool(ABSTAIN.search(answer))
        return float(det["abstained"]), det
    if cat == "translation":
        _, source = split_task(q["question"])
        src_nums, out_nums = numbers_in(source), numbers_in(answer)
        det["terms_ok"] = _rx(q.get("expect"), n)
        det["numbers_kept"] = src_nums <= out_nums and out_nums <= (src_nums | number_words_in(source))      # digits for an English number word (twenty -> 20) are not new
        det["english_leak"] = len(english_leak(answer))
        return float(det["terms_ok"] and det["numbers_kept"] and det["english_leak"] == 0 and not refused), det
    if cat == "tech_paragraph":
        det["key_match"] = _rx(q.get("expect"), n)
        det["foreign"] = len(foreign_letters(answer))
        return float(det["key_match"] and len(sents) >= 3 and det["foreign"] == 0 and not refused), det
    if cat == "everyday":
        det["foreign"] = len(foreign_letters(answer))
        return float(len(sents) >= 3 and det["foreign"] == 0 and "�" not in answer and not refused), det
    if cat == "long_essay":
        det["sections"] = len(rec.get("sections") or []) or len(re.findall(r"\n\n", answer)) + 1
        return float(det["n_words"] >= ESSAY_MIN_WORDS and det["sections"] >= 2 and not refused), det
    return None, det


def common_metrics(q, rec):
    """Metrics that apply to every answer: citations, foreign letters, junk, style rules, backend health."""
    a = rec.get("answer") or ""
    sources = rec.get("sources") or []
    marks = [int(to_en_digits(m)) for m in CITE.findall(a)]
    out = dict(
        foreign_letters=len(foreign_letters(a)),
        junk="�" in a,
        cites=len(marks),
        fake_cites=bool(marks) and not sources,                         # citation marks with no source behind them
        bad_cite_number=any(m > len(sources) for m in marks) if sources else False,
        seconds=rec.get("seconds"),
        evidence_failed="evidence_failed" in (rec.get("flags") or []),
    )
    try:
        instr, inp = split_task(q["question"])
        strips = [Strip(passage_id=str(s.get("passage_id", i)), text=s.get("text", ""), tier=s.get("tier", "curated"), title=s.get("title", ""), text_en=s.get("text_en", ""))
                  for i, s in enumerate(sources)]
        sc = style_score(Sample(q["id"], instr, inp, a, strips or None))
        out["style_pass"] = bool(sc.all_pass)
        out["style_failed"] = [c.rule for c in sc.failed]
    except Exception as e:
        out["style_pass"], out["style_failed"] = None, [f"scorer error: {type(e).__name__}"]
    return out


# ------------------------------------------------------------------------------------------------------------------------ statistics (no numpy)
def mean(xs):
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else float("nan")


def bootstrap_ci(values, n=4000, seed=1, alpha=0.05):
    """95% percentile bootstrap interval of the mean of `values`."""
    import random
    vals = [v for v in values if v is not None]
    if not vals:
        return float("nan"), float("nan")
    rnd = random.Random(seed)
    means = sorted(sum(vals[rnd.randrange(len(vals))] for _ in vals) / len(vals) for _ in range(n))
    return means[int(alpha / 2 * n)], means[int((1 - alpha / 2) * n) - 1]


def paired_diff(a, b, n=4000, seed=1):
    """Mean of (a - b) over the questions both systems answered, with a paired bootstrap 95% interval. `a` and `b` are {qid: score}."""
    ids = [i for i in a if i in b and a[i] is not None and b[i] is not None]
    d = [a[i] - b[i] for i in ids]
    lo, hi = bootstrap_ci(d, n, seed)
    return dict(n=len(ids), diff=mean(d), lo=lo, hi=hi)


def mcnemar_exact(a, b):
    """Exact two-sided McNemar test on binary outcomes {qid: 0/1}: (only a right, only b right, p-value)."""
    from math import comb
    ids = [i for i in a if i in b and a[i] is not None and b[i] is not None]
    only_a = sum(1 for i in ids if a[i] >= 1 and b[i] < 1)
    only_b = sum(1 for i in ids if b[i] >= 1 and a[i] < 1)
    n = only_a + only_b
    if n == 0:
        return only_a, only_b, 1.0
    k = min(only_a, only_b)
    return only_a, only_b, min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n)


def cohen_kappa(x, y):
    """Cohen's kappa for two raters' labels on the same items."""
    pairs = [(p, q) for p, q in zip(x, y) if p not in ("", None) and q not in ("", None)]
    if not pairs:
        return float("nan")
    labels = sorted({v for pq in pairs for v in pq})
    n = len(pairs)
    po = sum(p == q for p, q in pairs) / n
    pe = sum((sum(p == l for p, _ in pairs) / n) * (sum(q == l for _, q in pairs) / n) for l in labels)
    return 1.0 if pe == 1 else (po - pe) / (1 - pe)
