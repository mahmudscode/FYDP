"""Shared paths and small helpers for the evaluation scripts. No model is loaded here."""
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)                      # bangla-cl-crag/
DATA = os.path.join(HERE, "data")
RESULTS = os.path.join(HERE, "results")
GRADING = os.path.join(HERE, "grading")
QUESTIONS = os.path.join(DATA, "questions.jsonl")
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

CATEGORIES = ["fact", "false_premise", "unanswerable", "tech_paragraph", "translation", "everyday", "long_essay"]


def read_jsonl(path):
    if not os.path.exists(path):
        return []
    out = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    out.append(json.loads(line))
                except ValueError:                # a half-written last line after a power cut
                    pass
    return out


def append_jsonl(path, obj):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(obj, ensure_ascii=False) + "\n")
        f.flush()
        os.fsync(f.fileno())                      # a power cut loses at most the answer being written


def load_questions(path=QUESTIONS, categories=None, ids=None, per_category=None):
    qs = read_jsonl(path)
    if categories:
        qs = [q for q in qs if q["category"] in categories]
    if ids:
        qs = [q for q in qs if q["id"] in ids]
    if per_category:
        seen, kept = {}, []
        for q in qs:
            seen[q["category"]] = seen.get(q["category"], 0) + 1
            if seen[q["category"]] <= per_category:
                kept.append(q)
        qs = kept
    return qs


def split_task(question):
    """(instruction, input_text) for a translation row (instruction, blank line, text); (question, "") for everything else."""
    if "\n\n" in question:
        a, b = question.split("\n\n", 1)
        return a.strip(), b.strip()
    return question.strip(), ""


def system_files():
    if not os.path.isdir(RESULTS):
        return {}
    return {f[:-6]: os.path.join(RESULTS, f) for f in sorted(os.listdir(RESULTS)) if f.endswith(".jsonl")}


def ensure_utf8_stdout():
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
