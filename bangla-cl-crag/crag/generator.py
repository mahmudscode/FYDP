"""The writer: v6 ChatML prompt, OpenAI-compatible client for LM Studio, loop detector, length limit (docs/PIPELINE.md sections 5 and 6)."""
from __future__ import annotations

import json
import re
import unicodedata
import urllib.error
import urllib.request
from typing import Dict, List, Optional, Protocol, Sequence

from .config import CFG, IM_END, IM_START, REQUEST_LABEL, STOP_SEQUENCES, SYSTEM_PROMPT, Config, guard_off
from .normalize import clean, split_sentences, to_bn_digits, word_count
from .types import Strip


class LLMError(RuntimeError):
    pass


class LLM(Protocol):
    def generate(self, prompt: str, temperature: float, max_tokens: int, repeat_penalty: float) -> str: ...


def render_chatml(user: str, history: Sequence[Dict[str, str]] = ()) -> str:
    """The v6 ChatML prompt, identical to notebook 06q `render_prompt` (built by hand, never with the tokenizer's template).
    `history`: earlier chat messages ({role, content}), in the same form as the v6 multi-turn conversations."""
    out = f"{IM_START}system\n{SYSTEM_PROMPT}{IM_END}\n"
    for m in history:
        out += f"{IM_START}{m['role']}\n{m['content']}{IM_END}\n"
    return out + f"{IM_START}user\n{user}{IM_END}\n{IM_START}assistant\n"


def qa_user_turn(query: str, strips: Sequence[Strip], extra: str = "") -> str:
    """The user turn of a grounded request: sources block, blank line, `অনুরোধ:` + request. `extra` (the one retry) is appended to the request."""
    request = query.strip() + (" " + extra.strip() if extra else "")
    sources = "\n".join(f"[{to_bn_digits(str(i + 1))}] {s.text}" for i, s in enumerate(strips))
    return f"উৎস:\n{sources}\n\n{REQUEST_LABEL} {request}"


def direct_user_turn(instruction: str, user_text: str = "") -> str:
    """No sources: the request, and the user's own text after a blank line (as in the v6 document and rewrite pairs)."""
    return instruction.strip() + (("\n\n" + user_text.strip()) if user_text.strip() else "")


def build_prompt(query: str, strips: Sequence[Strip], extra: str = "", history: Sequence[Dict[str, str]] = ()) -> str:
    return render_chatml(qa_user_turn(query, strips, extra), history)


def build_direct_prompt(instruction: str, user_text: str = "", history: Sequence[Dict[str, str]] = ()) -> str:
    return render_chatml(direct_user_turn(instruction, user_text), history)


_OK_SCRIPTS = ("BENGALI", "LATIN", "DIGIT", "SPACE", "ZERO WIDTH", "GREEK")        # Greek letters stay: α β π Ω μ θ λ Δ are normal in physics and maths


def cut_junk(text: str) -> str:
    """Cut the answer at the first sign that the writer ran on past the end of its turn. The 06q adapter never emits `<|im_end|>`: after the last correct sentence it writes a
    stray "\ufffd" and then junk ("(egt)", "user", Cyrillic / Arabic / Chinese / Lao words). In 49 of 50 saved answers the junk began at that marker or at a character
    of a script that is not Bangla, Latin or Greek; everything before it was clean. Digits, punctuation, symbols and combining marks never count as junk."""
    for i, ch in enumerate(text):
        if ch == "\ufffd":
            return text[:i].rstrip()
        if ch in "\n\t " or unicodedata.category(ch)[0] in "PSNZ" or unicodedata.category(ch) in ("Mn", "Mc", "Cf"):
            continue
        if not unicodedata.name(ch, "").startswith(_OK_SCRIPTS):
            return text[:i].rstrip()
    return text


_BN_CH = re.compile(r"[\u0980-\u09FF]")
_LATIN_CH = re.compile(r"[A-Za-z]")
_SENT_END = "।?!"


def cut_mixed_script(text: str) -> str:
    """Cut at the first word that glues Latin letters to Bangla letters ("zaিasবাংলা"): the writer's run-on junk. A real term is either all Latin
    ("TCP/IP", "O(log n)") or all Bangla, with a space or punctuation between them, so such a word is never genuine."""
    for m in re.finditer(r"\S+", text):
        w = m.group()
        if _BN_CH.search(w) and _LATIN_CH.search(w):
            head = w[:_LATIN_CH.search(w).start()]
            k = max(head.rfind(c) for c in "।?!")
            if k >= 0:                                         # junk glued right after a FINISHED sentence ("০.৫।.AbsoluteConstraints"): keep the sentence, cut the junk.
                return (text[:m.start()] + head[:k + 1]).rstrip()     # (Cutting at the start of the word threw away the real end of the answer: the last number, or the whole last sentence.)
            return text[:m.start()].rstrip()
    return text


def end_at_sentence(text: str) -> str:
    """Drop an unfinished last sentence: the writer never ends its turn, so a tail without ।/?/! is run-on text (answer cut mid-word).
    Keeps the text unchanged when it holds no complete sentence at all, and keeps a trailing citation ("... [১]")."""
    t = text.rstrip()
    core = re.sub(r"(\s*\[[০-৯]+\])+$", "", t)
    if not core or core[-1] in _SENT_END:
        return t
    m = re.match(r"^.*[।?!](?:\s*\[[০-৯]+\])*", t, re.S)           # the last complete sentence, with the citation written after its full stop
    return m.group() if m else t


_WORD_RUN = re.compile(r"(\S+)(?:\s+\1){3,}")


def cut_word_runs(text: str) -> str:
    """Cut at a word repeated 4 or more times in a row ("গতির গতির গতির গতির ..."): the writer got stuck. Keeps the first occurrence and drops the rest;
    the sentence it was in has no ending, so `end_at_sentence` removes it too."""
    m = _WORD_RUN.search(text)
    return text[:m.start() + len(m.group(1))].rstrip() if m else text


def clean_output(raw: str, finished: bool = False) -> str:
    """All writer-output cleanup in one place. `finished`: the model ended its turn itself, so the end of the text is trusted."""
    t = cut_word_runs(cut_mixed_script(cut_junk(raw)))
    return t if finished else end_at_sentence(t)


def glitch(raw: str) -> bool:
    """True when the writer put letters of another script (Cyrillic, Arabic, Chinese, ...) INSIDE its answer, before the end marker. At repeat penalty 1.12 it wrote
    "স пропোশনাল" for "proportional"; `cut_junk` then cut the answer at that word. A glitch like this is worth one new try with a lower repeat penalty."""
    end = raw.find("\ufffd")
    return any(unicodedata.category(c)[0] == "L" and not unicodedata.name(c, "").startswith(_OK_SCRIPTS) for c in (raw if end < 0 else raw[:end]))


def generate_guarded(llm: "LLM", prompt: str, temperature: float, max_tokens: int, repeat_penalty: float) -> str:
    """The writer call. If the answer has a foreign-script glitch inside it, ask once more with the repeat penalty lowered by 0.07 (not below 1.0) and use that answer if it is clean."""
    raw = llm.generate(prompt, temperature, max_tokens, repeat_penalty)
    if glitch(raw) and repeat_penalty > 1.0 and not guard_off("glitch"):
        again = llm.generate(prompt, temperature, max_tokens, max(1.0, round(repeat_penalty - 0.07, 2)))
        if not glitch(again):
            return again
    return raw


def cut_at_stop(text: str, stops: Sequence[str] = STOP_SEQUENCES) -> str:
    for s in stops:
        i = text.find(s)
        if i >= 0:
            text = text[:i]
    return text.strip()


def cut_loops(text: str) -> str:
    """Stop at the first sentence that repeats an earlier one (the writer sometimes loops on open questions)."""
    seen, out = set(), []
    for s in split_sentences(text):
        key = clean(s)
        if key in seen:
            break
        seen.add(key); out.append(s)
    return " ".join(out)


def trim_to_words(text: str, max_words: int) -> str:
    out, n = [], 0
    for s in split_sentences(text):
        w = word_count(s)
        if out and n + w > max_words:
            break
        out.append(s); n += w
    return " ".join(out)


def postprocess(raw: str, cfg: Config = CFG) -> str:
    return trim_to_words(cut_loops(cut_at_stop(clean_output(raw))), cfg.max_answer_words)


class LMStudioClient:
    """POST {url}/completions (OpenAI-compatible). `repeat_penalty` is an LM Studio extension: confirm that the installed
    version honours it when the GGUF is first loaded (Phase 4 of the roadmap)."""

    def __init__(self, cfg: Config = CFG):
        self.cfg = cfg

    def models(self) -> Optional[List[str]]:
        """Model ids LM Studio reports, or None if the server is not reachable (used by the UI health banner)."""
        try:
            with urllib.request.urlopen(self.cfg.llm_url.rstrip("/") + "/models", timeout=2) as r:
                return [m.get("id", "?") for m in json.loads(r.read().decode("utf-8")).get("data", [])]
        except (urllib.error.URLError, TimeoutError, ValueError, OSError):
            return None

    def generate(self, prompt: str, temperature: float, max_tokens: int, repeat_penalty: float) -> str:
        body = json.dumps(dict(model=self.cfg.llm_model, prompt=prompt, temperature=temperature, max_tokens=max_tokens,
                               repeat_penalty=repeat_penalty, top_p=self.cfg.top_p, min_p=self.cfg.min_p, stop=STOP_SEQUENCES)).encode("utf-8")
        req = urllib.request.Request(self.cfg.llm_url.rstrip("/") + "/completions", data=body, headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=self.cfg.llm_timeout) as r:
                return json.loads(r.read().decode("utf-8"))["choices"][0]["text"]
        except (urllib.error.URLError, TimeoutError, KeyError, ValueError, OSError) as e:
            raise LLMError(str(e) or type(e).__name__) from e
