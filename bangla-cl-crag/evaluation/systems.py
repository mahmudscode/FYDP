"""The systems that are compared. Each takes one question row and returns one stored answer; run_eval.py calls them and saves the result.

Baselines (no pipeline):
  writer_alone   the fine-tuned Qwen writer in LM Studio, asked the question with NO sources (the model answers from memory)
  gemini_alone   Gemini through the API, asked the question with no sources, told to answer in formal Bangla
  gptoss_alone   GPT-OSS on Groq, the same
  backend_alone  the backend model chain alone, no sources: Gemini first, then GPT-OSS when Gemini is out of quota (the same providers, in the same order, as the pipeline's `auto` backend)
  rag_rerank     plain_rag plus the bge reranker: retrieve 15, rerank, keep the top 3 (the usual "good" RAG baseline: no grading, no web, no verifier, no refusal)
  plain_rag      the project's retriever (top 3 passages, no grading, no web, no verifier, no refusal) + the writer.  For translation and everyday rows there is
                 nothing to retrieve, so it is the writer alone.

The project pipeline (crag/pipeline.py, built once per run):
  crag_plain     backend model OFF and every guard OFF (CRAG_DISABLE=all): retrieve, grade, refine, write, verify, refuse. The "plain corrective RAG".
  crag_guards    backend OFF, every guard ON: the rule-based guards only
  crag_gptoss    backend GPT-OSS (Groq), every guard ON      crag_gemini  backend Gemini      crag_auto  Gemini then GPT-OSS
  abl_no_<guard> the full system (backend chosen with --ablation-backend, default gpt-oss) with ONE guard or step switched off (CRAG_DISABLE=<guard>)
Guards: dangling glitch techwrite yearcheck premise cites correction writer_refused paragraph searchhelp outline review  (what each does: README.md)
"""
import json
import os
import re
import time
import urllib.error
import urllib.request

from common import ROOT, split_task

GUARDS = ("dangling", "glitch", "techwrite", "yearcheck", "premise", "cites", "correction", "writer_refused", "paragraph", "searchhelp", "outline", "review", "glossary", "chunk", "termfix", "transcheck", "termsuggest")
# the categories where each guard can matter: an ablation runs only on these, to save time
ABLATION_CATEGORIES = {
    "dangling": ["fact", "false_premise"], "glitch": ["fact", "translation", "everyday", "tech_paragraph"], "techwrite": ["tech_paragraph"],
    "yearcheck": ["fact"], "premise": ["false_premise"], "cites": ["everyday"], "correction": ["false_premise"], "writer_refused": ["fact"],
    "paragraph": ["tech_paragraph"], "searchhelp": ["fact", "false_premise"], "outline": ["long_essay"], "review": ["everyday"],
    "glossary": ["translation"], "chunk": ["translation"], "termfix": ["translation"], "transcheck": ["translation"], "termsuggest": ["translation"],
}
BASELINES = ("writer_alone", "gemini_alone", "gptoss_alone", "backend_alone", "plain_rag", "rag_rerank")
PIPELINE = {
    "crag_plain": dict(backend="off", disable="all"),
    "crag_guards": dict(backend="off", disable=""),
    "crag_gptoss": dict(backend="gpt-oss", disable=""),
    "crag_gemini": dict(backend="gemini", disable=""),
    "crag_auto": dict(backend="auto", disable=""),
}
PRESETS = {
    "main": ["writer_alone", "gemini_alone", "plain_rag", "crag_plain", "crag_guards", "crag_gptoss", "crag_gemini"],
    "ablation": [f"abl_no_{g}" for g in GUARDS],
    "all": list(BASELINES) + list(PIPELINE) + [f"abl_no_{g}" for g in GUARDS],
}
SYSTEM_PROMPT_API = "আপনি বাংলা একাডেমিক ও কারিগরি লেখার সহায়ক। প্রমিত চলিত বাংলায় আনুষ্ঠানিক ভঙ্গিতে উত্তর দিন।"


def pipeline_config(system, ablation_backend="gpt-oss"):
    if system in PIPELINE:
        return PIPELINE[system]
    if system.startswith("abl_no_") and system[7:] in GUARDS:
        return dict(backend=ablation_backend, disable=system[7:])
    return None


def full_system_for(system, ablation_backend="gpt-oss"):
    """The system an ablation is compared with."""
    return {"gpt-oss": "crag_gptoss", "gemini": "crag_gemini", "auto": "crag_auto", "off": "crag_guards"}[ablation_backend] if system.startswith("abl_no_") else None


def needs(system, ablation_backend="gpt-oss"):
    """The prerequisites of a system: a set of 'lmstudio', 'gemini', 'groq', 'pipeline'."""
    need = set()
    cfg = pipeline_config(system, ablation_backend)
    if cfg:
        need |= {"lmstudio", "pipeline"}
        need |= {"gpt-oss": {"groq"}, "gemini": {"gemini"}, "auto": {"gemini", "groq"}, "off": set()}[cfg["backend"]]
    if system in ("writer_alone", "plain_rag", "rag_rerank"):
        need.add("lmstudio")
    if system in ("plain_rag", "rag_rerank"):
        need.add("pipeline")
    if system == "gemini_alone":
        need.add("gemini")
    if system == "gptoss_alone":
        need.add("groq")
    return need


class Context:
    """Builds the pipeline and the clients once. The environment is set BEFORE the crag modules are imported, because the config reads it at import time."""

    def __init__(self, kb, temperature, web, ablation_backend, reranker=None, device="cpu"):
        os.environ.setdefault("CRAG_KB_ACCEPT", "ok,draft")
        os.environ.update(CRAG_DENSE="0", CRAG_TEMPERATURE=str(temperature), CRAG_EVIDENCE="1", CRAG_SEARCH_HELP="1", CRAG_OUTLINE="1", CRAG_REVIEW="1", CRAG_TRANSCHECK="1", CRAG_TERMSUGGEST="1",
                          CRAG_RERANKER_DEVICE=device)
        rr = reranker or os.environ.get("CRAG_RERANKER") or os.path.join(os.path.dirname(ROOT), "models", "bge-reranker-v2-m3")
        if os.path.exists(rr) or "/" in rr:
            os.environ["CRAG_RERANKER"] = rr
        os.environ["CRAG_DISABLE"] = ""
        from crag import config                                    # also loads the API keys from .env
        from crag.config import CFG
        from crag.generator import LMStudioClient
        self.CFG, self.web, self.temperature, self.ablation_backend = CFG, web, temperature, ablation_backend
        self.kb = kb if os.path.isabs(kb) else os.path.join(ROOT, kb)
        self.llm = LMStudioClient(CFG)
        self._pipeline = None
        self._dead = {}                                          # provider name -> time until which an API-alone baseline skips it (it was out of quota or failing)

    @property
    def pipeline(self):
        if self._pipeline is None:
            from crag.factory import build_lite
            self._pipeline = build_lite(self.kb)
        return self._pipeline

    def available(self):
        """Which prerequisites are met right now."""
        have = {"pipeline"}
        if self.llm.models() is not None:
            have.add("lmstudio")
        if os.environ.get("GEMINI_API_KEY"):
            have.add("gemini")
        if os.environ.get("GROQ_API_KEY"):
            have.add("groq")
        return have

    # ------------------------------------------------------------------------------------------------------------------------ one answer
    def run(self, system, q):
        t0, rec = time.time(), dict(id=q["id"], category=q["category"], system=system)
        try:
            rec.update(self._run(system, q))
        except Exception as e:                                       # one failure must not stop a long run
            rec.update(answer="", route="error", flags=["harness_error"], error=f"{type(e).__name__}: {str(e)[:200]}")
        rec["seconds"] = round(time.time() - t0, 1)
        return rec

    def _run(self, system, q):
        cfg = pipeline_config(system, self.ablation_backend)
        if cfg:
            return self._pipeline_answer(cfg, q)
        if system == "writer_alone":
            return self._writer_alone(q)
        if system == "plain_rag":
            return self._plain_rag(q)
        if system == "rag_rerank":
            return self._plain_rag(q, rerank=True)
        if system in ("gemini_alone", "gptoss_alone"):
            return self._api_alone("gemini" if system == "gemini_alone" else "groq", q)
        if system == "backend_alone":
            return self._api_alone("", q)                     # every provider of the chain, in order
        raise ValueError(f"unknown system {system}")

    def _post_clean(self, raw, words):
        from dataclasses import replace
        from crag.generator import postprocess
        return postprocess(raw, replace(self.CFG, max_answer_words=words))

    def _writer_alone(self, q):
        from crag.generator import build_direct_prompt
        instr, text = split_task(q["question"])
        long = q["category"] in ("tech_paragraph", "long_essay", "translation", "everyday")
        raw = self.llm.generate(build_direct_prompt(instr, text), self.temperature, 700 if q["category"] == "long_essay" else 400 if long else 220, self.CFG.repeat_penalty)
        return dict(answer=self._post_clean(raw, 400 if long else 90), route="direct", flags=["no_sources"], sources=[])

    def _plain_rag(self, q, rerank=False):
        if q["category"] in ("translation", "everyday"):
            return self._writer_alone(q)
        from crag.generator import build_prompt
        from crag.types import Strip
        cands = self.pipeline.c.retriever.retrieve(q["question"])
        if rerank and cands:
            cands = cands[:15]
            logits = self.pipeline.c.reranker.score_raw(q["question"], [p.text[:700] for p in cands])
            cands = [p for _, p in sorted(zip(logits, cands), key=lambda x: -x[0])]
        cands = cands[:3]
        strips = [Strip(passage_id=p.id, text=p.text[:700], tier=p.tier, title=p.title, url=p.url) for p in cands]
        long = q["category"] in ("tech_paragraph", "long_essay")
        raw = self.llm.generate(build_prompt(q["question"], strips), self.temperature, 700 if q["category"] == "long_essay" else 400 if long else 220, self.CFG.repeat_penalty)
        return dict(answer=self._post_clean(raw, 400 if long else 90), route="rag_rerank" if rerank else "plain_rag", flags=[], sources=[s.to_dict() for s in strips])

    def _pipeline_answer(self, cfg, q):
        from crag.conversation import Conversation
        from crag.evidence import BACKEND
        os.environ["CRAG_DISABLE"] = cfg["disable"]
        token = BACKEND.set(cfg["backend"])
        try:
            r = self.pipeline.answer(q["question"], web=self.web, conv=Conversation())
        finally:
            BACKEND.reset(token)
            os.environ["CRAG_DISABLE"] = ""
        keep = ("answer", "route", "flags", "evidence", "review", "backend", "words", "target_words")
        out = {k: r.get(k) for k in keep if k in r}
        out["sources"] = [dict(passage_id=s.get("passage_id"), tier=s.get("tier"), title=s.get("title"), text=(s.get("text") or "")[:400]) for s in r.get("sources", [])]
        if r.get("sections"):
            out["sections"] = [s.get("heading") for s in r["sections"]]
        return out

    def _api_alone(self, which, q):
        from crag.evidence import default_providers
        provs = [p for p in default_providers() if p.name.startswith(which)]
        errors = []
        for p in provs:
            key = os.environ.get(p.key_env, "")
            if not key:
                errors.append(f"{p.name}: no key")
                continue
            if time.time() < self._dead.get(p.name, 0.0):
                errors.append(f"{p.name}: skipped (out of quota or failing a moment ago)")
                continue
            body = dict(model=p.model, temperature=0, max_tokens=2500, messages=[{"role": "system", "content": SYSTEM_PROMPT_API}, {"role": "user", "content": q["question"]}], **p.extra)
            for attempt in range(2):
                req = urllib.request.Request(p.url, data=json.dumps(body).encode("utf-8"), headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json", "User-Agent": "bangla-cl-crag-eval/0.1"})
                try:
                    with urllib.request.urlopen(req, timeout=60) as r:
                        text = json.loads(r.read().decode("utf-8"))["choices"][0]["message"]["content"] or ""
                    return dict(answer=text.strip(), route="api_alone", flags=["no_sources", p.name], sources=[])
                except urllib.error.HTTPError as e:
                    msg = ""
                    try:
                        msg = e.read().decode("utf-8", "ignore")
                    except Exception:
                        pass
                    errors.append(f"{p.name}: HTTP {e.code}")
                    if e.code == 429:
                        m = re.search(r"(?:retry|try again) in (?:(\d+)m)?\s*([0-9.]+)\s*(ms|s)?", msg)
                        wait = (float(m.group(2)) / (1000 if m.group(3) == "ms" else 1) + (60 * int(m.group(1)) if m.group(1) else 0)) if m else 15.0
                        if wait > 40 or attempt == 1:             # a daily limit, or still limited after one wait: skip this model for a while
                            self._dead[p.name] = time.time() + (900 if wait > 40 else 120)
                            break
                        time.sleep(wait + 1)
                        continue
                    self._dead[p.name] = time.time() + 120
                    break
                except Exception as e:                               # timeout, network
                    errors.append(f"{p.name}: {type(e).__name__}")
                    self._dead[p.name] = time.time() + 120
                    break
        raise RuntimeError("; ".join(errors) or "no provider")
