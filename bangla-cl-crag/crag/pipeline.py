"""The orchestrator (docs/PIPELINE.md): route -> retrieve -> grade -> correct -> refine -> write -> verify -> answer | refuse.

Every module is injected (Components), so the whole flow is tested with fakes and no GPU. A module error never becomes a crash:
it becomes a refusal or a degraded answer with the reason in `flags`.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any, Dict, List, Optional, Tuple

import os
import re

from .config import CANNED, CFG, OUT_OF_SCOPE, REFUSAL, Config, guard_off
from .conversation import Conversation, condense, topic_of
from .generator import LLM, LLMError, build_direct_prompt, generate_guarded, build_prompt, clean_output, cut_at_stop, cut_junk, cut_loops, direct_user_turn, postprocess, qa_user_turn
from .evidence import correction_ok, current_backend
from .grader import TIME_QUESTION, YEAR, Reranker, grade
from .memory_updater import PendingStore
from .normalize import QUESTION_WORDS, content_terms, number_words_in, numbers_in, split_sentences, stem, word_count, words
from .refiner import drop_dangling, refine
from .topics import is_technical
from .retriever import HybridRetriever
from .router import BN_WORD, CODE_WORDS, route
from .term_check import expected_terms, fix_terms, missing_of, missing_terms
from .term_check import hint as term_hint
from .normalize import mostly_latin, to_bn_digits
from .types import AMBIGUOUS, CORRECT, INCORRECT, Passage, Strip
from .verifier import NLI, extractive_answer, verify_answer
from .web_fallback import WebCorrector

ORDINAL = re.compile(r"[০-৯0-9]+\s*(?:তম|ম)(?![ঀ-৿])")          # "৭০তম", "৯৫তম": a rank that the question assumes exists
PREMISE_NOTE = "প্রশ্নের ধারণাটি প্রদত্ত উৎসের সঙ্গে মেলে না। উৎসে যা বলা হয়েছে:"
PREMISE_ONLY = "প্রশ্নের ধারণাটি প্রদত্ত উৎসের সঙ্গে মেলে না।"          # a false premise with no quote that could be verified: the writer must not answer the question as asked
RETRY_NOTE = "পূর্ববর্তী উত্তরের কিছু বাক্য উৎস দ্বারা সমর্থিত ছিল না। শুধু উৎসে থাকা তথ্য ব্যবহার করে সংক্ষেপে লিখুন।"
TRANSFORM_BLOCKED = "দুঃখিত, উত্তরে আপনার দেওয়া লেখার বাইরের তথ্য যুক্ত হয়েছে, তাই তা দেখানো হলো না। অনুগ্রহ করে আবার চেষ্টা করুন।"
CONTENT_REASONS = ("only ", "numbers not in the source", "formula symbols not in the source")
ENGLISH_BLOCKED = "দুঃখিত, এই অনুরোধের উত্তর বাংলায় লেখা যায়নি। অনুগ্রহ করে প্রশ্নটি বাংলায় লিখুন।"
LLM_DOWN = "[মডেল সার্ভারে সংযোগ করা যায়নি]"


@dataclass
class Components:
    retriever: HybridRetriever
    reranker: Reranker
    llm: LLM
    store: Optional[PendingStore] = None
    web: Optional[WebCorrector] = None
    nli: Optional[NLI] = None
    queue: Optional[Any] = None          # ResearchQueue: topics that could not be answered, for the researcher job (crag/research.py)
    agent: Optional[Any] = None          # crag/agent.QueryAgent: a background LLM that turns an English request into a Bangla one (CRAG_AGENT=1)
    term_suggest: Optional[Any] = None   # crag/term_suggest.TermSuggester: Bangla terms for English technical words the glossary lacks (CRAG_TERMSUGGEST=1)
    trans_check: Optional[Any] = None    # crag/translation_check.TranslationChecker: judges whether a translation kept the meaning (CRAG_TRANSCHECK=1)
    reviewer: Optional[Any] = None       # crag/reviewer.Reviewer: marks nonsense sentences in a paragraph written without sources (CRAG_REVIEW=1)
    search_help: Optional[Any] = None    # crag/search_help.SearchHelper: names other terms to search for when retrieval finds too little (CRAG_SEARCH_HELP=1)
    outline: Optional[Any] = None        # crag/outline.OutlineAgent: plans the sections of a long essay from the sources (CRAG_OUTLINE=1)
    router_agent: Optional[Any] = None   # crag/router_agent.RouterAgent: a background LLM given the router's rules (CRAG_ROUTER_AGENT=shadow|fallback)
    evidence: Optional[Any] = None       # crag/evidence.EvidenceAgent: a background LLM that picks the quotes that answer the question; every quote is checked in code (CRAG_EVIDENCE=1)


def added_content(output: str, source: str, max_growth: float = 1.6, min_new: int = 4) -> bool:
    """True if a rewrite is much LONGER than the user's text and brings several new content words: a sign that it invented content.
    Word overlap alone cannot be used: a good formal rewrite replaces almost every word (তথ্য -> উপাত্ত, ছেলে আর মেয়ে -> ছাত্র ও ছাত্রী, সার্ভে -> জরিপ),
    but it keeps the length (0.85 to 1.15 on the 20 reviewed rewrite pairs), while invented text was 2.0 to 2.25 times as long.
    A warning, not a block: only the NLI model can really check that the meaning is kept."""
    n_in, n_out = word_count(source), word_count(output)
    new = set(content_terms(output)) - set(content_terms(source))
    return n_in > 0 and n_out / n_in > max_growth and len(new) >= min_new


def english_chunks(text: str, size: int = 1) -> List[str]:
    """An English text in pieces of `size` sentences (default one: the writer often translates only the first sentence of what it is given); a text of one sentence stays whole."""
    sents = [x for x in re.split(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(])", text.strip()) if x.strip()]
    if len(sents) < 2:
        return [text]
    return [" ".join(sents[i:i + size]) for i in range(0, len(sents), size)]


class CRAGPipeline:
    docs_only = False          # workspace mode (crag/workspace.py): answer from the user's documents only

    def __init__(self, components: Components, cfg: Config = CFG):
        self.c, self.cfg = components, cfg

    # ------------------------------------------------------------------------------------------------------------------
    def answer(self, query: str, web: Optional[bool] = None, conv: Optional[Conversation] = None) -> Dict[str, Any]:
        """`conv`: the conversation so far (crag/conversation.py). It is read for follow-ups and updated with this turn when the answer is not a refusal."""
        asked, plan, agent_error = query, None, ""
        if self.c.agent is not None and not self.docs_only:
            from .agent import effective_request, needs_agent
            if needs_agent(query) and route(query, has_history=bool(conv and conv.turns))["kind"] not in ("chat", "followup"):
                plan = self.c.agent.plan(query)
                if plan:
                    query = effective_request(plan) or query
                else:
                    agent_error = getattr(self.c.agent, "last_error", "") or "no plan"
        trace: Dict[str, Any] = {}
        r = self._answer(query, web, conv, trace)
        r.update(trace)
        r["backend"] = current_backend()
        if agent_error:
            r["agent"] = dict(error=agent_error)
            r["flags"] = list(r["flags"]) + ["agent_failed"]
        if plan:
            r["agent"] = dict(plan, asked=asked, used=query != asked)             # what the background LLM understood; the answer itself never comes from it
            r["flags"] = list(r["flags"]) + ["agent_rewrite" if query != asked else "agent_checked"]
            r["query"] = asked
        if conv is not None and r["route"] not in ("refused", "error") and r.get("turn"):
            conv.add(r["turn"]["user"], r["turn"]["assistant"], r.get("topic", ""))
        if self.c.queue is not None and not self.docs_only and r["answer"] == REFUSAL and r["kind"] in ("qa", "long"):
            from .router import route as _route
            from .web_fallback import topic_words
            t = _route(query)
            topic = t.get("topic") or " ".join(topic_words(query))
            if topic and self.c.queue.add(topic, query):
                r["flags"] = list(r["flags"]) + ["queued_for_research"]
        return r

    def _answer(self, query: str, web: Optional[bool] = None, conv: Optional[Conversation] = None, trace: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        task = route(query, has_history=bool(conv and conv.turns))
        ra_agent = self.c.router_agent
        if ra_agent is not None and not self.docs_only:                    # the router agent, given the router's rules: `shadow` only records, `fallback` acts when no rule matched
            rule_kind = task["kind"]
            # `default` is also set for every ordinary question (qa is the fall-through), so in fallback mode a request that is clearly a question is not sent
            ask = ra_agent.mode == "shadow" or (task.get("default") and "?" not in query and not (set(words(query)) & QUESTION_WORDS))
            ra = ra_agent.classify(query) if ask else None
            if ra is not None and ra_agent.mode == "fallback" and task.get("default"):
                from .planner import apply_plan
                task = apply_plan(task, ra, query)
            if trace is not None:
                trace["router_agent"] = dict(mode=ra_agent.mode, rule=rule_kind, agent=(ra or {}).get("kind"), provider=(ra or {}).get("provider", ""), acted=task["kind"] != rule_kind, error="" if ra is not None else ra_agent.last_error)
        if task.get("default") and self.cfg.planner and not self.docs_only:
            from .planner import apply_plan, plan_request
            task = apply_plan(task, plan_request(query, self.c.llm, self.cfg), query)
        if task["kind"] == "write" and not self.docs_only and not guard_off("techwrite") and is_technical(query):         # a technical topic is never written from the model's memory: ask about it and answer from sources
            from .orchestrator import extract_word_count, technical_question
            tw = extract_word_count(query)
            query = technical_question(query)
            task = dict(kind="qa", instruction=query, input="", technical_write=True, target_words=tw)
        if self.docs_only and task["kind"] in ("out_of_scope", "write", "general"):
            task = dict(kind="qa", instruction=query, input="")          # the documents decide what is in scope; every request is answered from them
        translator = getattr(self.c.web, "translator", None)
        if task["kind"] == "general" and translator is not None and not CODE_WORDS.search(query) and not self.docs_only:
            try:                                                           # an English question about our subjects: answer it from the sources, not from the writer's memory
                bn = translator.en_to_bn(query)
            except Exception:                                              # translator unavailable: fall back to the direct route
                bn = ""
            if bn and BN_WORD.search(bn):
                task = dict(kind="qa", instruction=bn, input="", from_english=True)
                query = bn
        if task["kind"] == "out_of_scope" and not self.cfg.out_of_scope_refuse and not self.docs_only and self.cfg.web_enabled and self.c.web is not None:
            task = dict(kind="qa", instruction=query, input="")          # never "out of topic": search the web and store what is found; refuse only if nothing is found
        if task["kind"] == "out_of_scope":
            return self._result(query, "refused", OUT_OF_SCOPE, flags=["out_of_scope"])
        if task["kind"] == "long":
            from .orchestrator import write_long
            return write_long(self, task["topic"], task["words"], query)
        if task["kind"] != "qa":
            return self._direct(query, task, conv)

        query = condense(query, conv)                                          # "এর প্রকারভেদ কী?" gets the last topic back
        idf = getattr(self.c.retriever, "idf", None)
        found = self.c.retriever.retrieve(query)
        g = grade(query, found, self.c.reranker, self.cfg, idf)
        use_web = self.cfg.web_enabled if web is None else web
        flags: List[str] = ["technical_write"] if task.get("technical_write") else []
        helped: List[str] = []                                                 # search help: other names to search for when the first search was not good enough
        if g.outcome != CORRECT and self.c.search_help is not None and not self.docs_only and not guard_off("searchhelp") and current_backend() != "off":
            helped = self.c.search_help.suggest(query)
            seen, extra = {p.id for p in found}, []
            for term in helped:
                for p in self.c.retriever.retrieve(term):
                    if p.id not in seen:
                        seen.add(p.id); extra.append(p)
            if extra:
                g = grade(query, found + extra, self.c.reranker, self.cfg, idf)        # graded again against the ORIGINAL question
            flags.append("search_help" if helped else "search_help_none")
        judged = bool(helped) and self.c.evidence is not None and current_backend() != "off"                  # a borderline case found with search help: the evidence agent decides, not the key-word veto
        web_info: Dict[str, Any] = {"status": "not needed" if g.outcome == CORRECT else "skipped"}
        long_section = getattr(self, "_long_section", False)
        if g.verified_hit and long_section:
            seen_ids = {p.id for p in g.strong}
            evidence = list(g.strong) + [p for p in g.ranked if p.id not in seen_ids]      # in a long essay, keep the verified KB passage first AND keep distinct corpus passages
        else:
            evidence = list(g.strong) if g.verified_hit else list(g.ranked)                # a strong verified passage is the ONLY source for short QA
        route_name = "local"

        if g.outcome == CORRECT and use_web and self.c.web is not None and long_section and (len(evidence) < 3 or sum(word_count(p.text) for p in evidence[:4]) < 150):
            res = self.c.web.lookup(query)                                                 # a long-essay section with thin local material: fetch one extra Wikipedia page
            if res.status == "found" and res.passage is not None and all(p.id != res.passage.id for p in evidence):
                evidence = evidence + [res.passage]
                route_name = "local+web"
                web_info = {"status": res.status, "detail": res.detail}
                flags.append("web_unreviewed")
                if self.c.store is not None:
                    web_info["store"] = self.c.store.add_new(res.passage, res.checks, known=list(g.ranked), near=self.cfg.dup_overlap)
                    flags.append("web_" + web_info["store"]["status"])
        elif g.outcome == CORRECT and use_web and self.cfg.web_always and self.c.web is not None and self.c.store is not None:
            res = self.c.web.lookup(query)                                        # the local evidence is good and is the ONLY source of this answer; the web only grows the store
            if res.status == "found" and res.passage is not None:
                web_info = {"status": "stored only", "detail": res.detail, "store": self.c.store.add_new(res.passage, res.checks, known=list(g.ranked), near=self.cfg.dup_overlap)}
                flags.append("web_" + web_info["store"]["status"])

        if g.outcome in (AMBIGUOUS, INCORRECT) and use_web and self.c.web is not None:
            res = self.c.web.lookup(query)
            for term in helped[:2]:                                            # the question's own words found no page: try the names the helper gave
                if res.status == "found":
                    break
                res = self.c.web.lookup(term)
            web_info = {"status": res.status, "detail": res.detail}
            if res.status == "found" and res.passage is not None:
                if g.outcome == INCORRECT or g.key_missing:          # local passages that lack a key word of the question are a near-miss: web evidence only
                    wg = grade(query, [res.passage], self.c.reranker, self.cfg, idf)     # the fetched page itself must match the question
                    if wg.outcome == INCORRECT or (wg.key_missing and not judged):
                        web_info["status"] = "rejected"; web_info["detail"] = "fetched page does not match the question: " + wg.reason
                    else:
                        evidence, route_name = [res.passage], "web"
                else:
                    evidence, route_name = [res.passage] + evidence, "local+web"
                if route_name != "local":
                    flags.append("web_unreviewed")
                    if self.c.store is not None:                                  # quarantine only, never verified; only what is not already known is stored
                        web_info["store"] = self.c.store.add_new(res.passage, res.checks, known=list(g.ranked), near=self.cfg.dup_overlap)
                        flags.append("web_" + web_info["store"]["status"])

        if route_name == "local" and not (judged and g.ranked) and (g.outcome == INCORRECT or (g.outcome == AMBIGUOUS and (g.definition_ok is False or g.key_missing))):
            return self._result(query, "refused", REFUSAL, grade=g, web=web_info, flags=flags + ["no_evidence"])
        if g.outcome == AMBIGUOUS and route_name == "local":
            flags.append("ambiguous_local")

        refine_cfg = replace(self.cfg, max_sources=max(self.cfg.max_sources, 5), max_strips=max(self.cfg.max_strips, 14)) if task.get("technical_write") else self.cfg
        strips = refine(query, evidence, self.c.reranker, refine_cfg)
        if not guard_off("dangling"):
            strips = drop_dangling(query, strips)
        if not strips:
            return self._result(query, "refused", REFUSAL, grade=g, web=web_info, flags=flags + ["no_strips"])
        ev_info, rule_strips = None, strips
        target_words = task.get("target_words")
        if self.c.evidence is not None and not self.docs_only and current_backend() != "off":      # the evidence agent: quotes checked in code; it can also see a wrong-subject passage or a false premise
            ev = self.c.evidence.select(query, strips, paragraph=(bool(task.get("technical_write")) or long_section) and not guard_off("paragraph"), target_words=target_words)
            if ev is not None and ev.verdict == "insufficient" and self.c.search_help is not None and not guard_off("premise") and ORDINAL.search(query):
                ev2 = self._premise_check(query, idf)                                  # "the 70th district": check what the question assumes (how many districts exist)
                if ev2 is not None:
                    ev, strips = ev2[0], ev2[1]
                    flags.append("premise_checked")
            if ev is None:
                flags.append("evidence_failed")
                ev_info = dict(error=self.c.evidence.last_error)
                if judged and (g.outcome == INCORRECT or g.key_missing or g.definition_ok is False):          # weak evidence and nobody to judge it: refuse as the rules would have
                    r = self._result(query, "refused", REFUSAL, grade=g, web=web_info, flags=flags + ["no_evidence"], strips=strips)
                    r["evidence"] = ev_info
                    return r
            else:
                ev_info = ev.summary()
                ev_info["rejected"] = [dict(source=r["source"], title=rule_strips[r["source"] - 1].title, text=rule_strips[r["source"] - 1].text[:160], reason=r["reason"]) for r in ev.rejected if r["source"] <= len(rule_strips)]
                flags.append("evidence_" + ev.verdict)
                if ev.verdict == "false_premise" and not ev.strips:
                    r = self._result(query, route_name, PREMISE_ONLY, grade=g, web=web_info, flags=flags + ["false_premise"], strips=strips)
                    r["evidence"] = ev_info
                    return r
                if ev.verdict == "false_premise" and ev.correction and not guard_off("correction") and correction_ok(ev.correction, " ".join(s.text for s in ev.strips), query):
                    marks = "".join(f"[{to_bn_digits(str(i + 1))}]" for i in range(len(ev.strips)))
                    r = self._result(query, route_name, f"{ev.correction.strip()} {marks}", grade=g, web=web_info, flags=flags + ["false_premise", "premise_corrected"], strips=ev.strips)
                    r["evidence"] = ev_info
                    return r
                if ev.verdict == "false_premise":
                    cited = " ".join(f"{s.text} [{to_bn_digits(str(i + 1))}]" for i, s in enumerate(ev.strips))
                    r = self._result(query, route_name, f"{PREMISE_NOTE} {cited}", grade=g, web=web_info, flags=flags + ["false_premise"], strips=ev.strips)
                    r["evidence"] = ev_info
                    return r
                if ev.verdict == "insufficient" and (judged or os.environ.get("CRAG_EVIDENCE_STRICT") == "1"):      # soft by default: the rule-based sources are kept (the agent was too literal on Newton, stack, RAM)
                    r = self._result(query, "refused", REFUSAL, grade=g, web=web_info, flags=flags + ["no_evidence"], strips=strips)
                    r["evidence"] = ev_info
                    return r
                if ev.verdict == "insufficient":
                    flags.append("evidence_soft")                                  # insufficient, but not refused: the rule-based sources stay
                elif ev.strips:
                    strips = ev.strips
                    if TIME_QUESTION.search(query) and not guard_off("yearcheck") and not any(YEAR.search(s.text) for s in strips):      # a "when" question: the agent kept no sentence with a year, so add the rule-based ones after its own
                        have = {s.passage_id for s in strips}
                        strips = strips + [s for s in rule_strips if s.passage_id not in have][:2]
                        flags.append("evidence_widened")
                    if task.get("technical_write") and not guard_off("paragraph"):
                        min_ev_words = max(80, int(target_words * 1.2)) if target_words else 100
                        if sum(word_count(s.text) for s in strips) < min_ev_words:
                            have = {s.passage_id for s in strips}
                            extra_strips = [s for s in rule_strips if s.passage_id not in have][:2]
                            if extra_strips:
                                strips = strips + extra_strips
                                if "evidence_widened" not in flags:
                                    flags.append("evidence_widened")
                else:
                    flags.append("evidence_unverified")                          # no quote of the agent was found in the passages: keep the rule-based strips
        topic_clean = re.sub(r"\s*কী\?$", "", query)
        if task.get("technical_write") and not guard_off("paragraph"):
            if target_words:
                request = f"{topic_clean} সম্পর্কে উৎস অনুযায়ী প্রায় {to_bn_digits(str(target_words))} শব্দে একটি বিস্তারিত অনুচ্ছেদ লিখুন।"
            else:
                request = f"{topic_clean} সম্পর্কে উৎস অনুযায়ী একটি অনুচ্ছেদ লিখুন।"
        else:
            request = None
        r = self._write_and_verify(query, strips, g, web_info, route_name, flags, conv, request=request, target_words=target_words)
        if ev_info is not None:
            r["evidence"] = ev_info
        if g.outcome == CORRECT and g.key_missing and not g.verified_hit:      # accepted on a strong reranker score although the top passage lacks some question words: say which (data only; the writer's own notes do the wording)
            bad = set(g.key_missing)
            r["missing_terms"] = [w for w in dict.fromkeys(words(query)) if stem(w) in bad]
        return r

    def _premise_check(self, query: str, idf):
        """A second look for a question with a number or rank ("৭০তম জেলা") that the sources could not answer: the helper names the fact that must be true (the number of districts),
        it is searched like any question, and the evidence agent judges the ORIGINAL question against what is found. Returns (evidence, strips) only for a false premise."""
        pq = self.c.search_help.premise_question(query)
        if not pq:
            return None
        g2 = grade(pq, self.c.retriever.retrieve(pq), self.c.reranker, self.cfg, idf)
        found = list(g2.strong) if g2.verified_hit else list(g2.ranked)
        strips2 = drop_dangling(pq, refine(pq, found, self.c.reranker, self.cfg)) if found else []
        ev2 = self.c.evidence.select(query, strips2, tag="|premise") if strips2 else None
        return (ev2, strips2) if ev2 is not None and ev2.verdict == "false_premise" and ev2.strips else None

    # ------------------------------------------------------------------------------------------------------------------
    def _write_and_verify(self, query: str, strips: List[Strip], g, web_info, route_name: str, flags: List[str], conv: Optional[Conversation] = None, request: Optional[str] = None, target_words: Optional[int] = None) -> Dict[str, Any]:
        if request:
            cap = max(150, int(target_words * 1.25)) if target_words else 150
            cfg = replace(self.cfg, max_answer_words=cap, max_tokens=max(700, cap * 7))          # Bangla is ~6.5 tokens/word on Qwen3: 520 tokens truncated at ~80 words
        else:
            cfg = self.cfg
        ask = request or query                                                                          # what the writer is asked (the paragraph request) can differ from what was searched
        verdict: Dict[str, Any] = {}
        answer: Optional[str] = None
        try:
            hist = conv.messages() if conv else []
            raw = generate_guarded(self.c.llm, build_prompt(ask, strips, history=hist), cfg.temperature, cfg.max_tokens, cfg.repeat_penalty)
            v = verify_answer(postprocess(raw, cfg), strips, self.c.nli, cfg)
            if not v.ok and cfg.retry_once:
                flags.append("retried")
                raw = generate_guarded(self.c.llm, build_prompt(ask, strips, RETRY_NOTE, history=hist), 0.0, cfg.max_tokens, cfg.repeat_penalty)
                v = verify_answer(postprocess(raw, cfg), strips, self.c.nli, cfg)
            verdict = dict(mode=v.mode, kept=len(v.kept), dropped=[dict(sentence=s, reasons=r) for s, r in v.dropped])
            writer_refused = bool(v.dropped) and all(s.strip().startswith(REFUSAL[:12]) for s, _ in v.dropped)      # the writer answered with its own "no information" sentence
            if writer_refused and not guard_off("writer_refused") and "evidence_answerable" in flags:
                flags.append("writer_refused")                                    # the evidence agent verified quotes that answer the question: show the best quoted sentence instead of a refusal
            elif not v.ok and v.dropped and all(any(r.startswith(CONTENT_REASONS) for r in rs) for _, rs in v.dropped):
                # Both tries said things the sources do not contain (words, numbers or symbols not in them): the sources do not answer this question.
                # Quoting their closest sentence would look like an answer; refuse instead. A drop for form (no citation) or for meaning (NLI) keeps the quote.
                verdict["outcome"] = "unsupported"
                return self._result(query, "refused", REFUSAL, grade=g, web=web_info, flags=flags + ["unsupported"], verifier=verdict, strips=strips)
            if v.ok:
                answer, verdict["outcome"] = v.text, "verified"
                if TIME_QUESTION.search(query) and not guard_off("yearcheck") and not YEAR.search(answer):          # a "when" question answered without a year: use the source sentence that has one
                    ext = extractive_answer(query, strips)
                    if ext and YEAR.search(ext):
                        answer, verdict["outcome"] = ext, "extractive"
                        flags.append("year_added")
                if v.dropped:
                    flags.append("partial")
        except LLMError as e:
            flags.append("writer_down")
            verdict = dict(mode="none", outcome="writer_down", detail=str(e))
        if answer is None:
            ext = extractive_answer(query, strips)
            if ext:
                answer = ext
                verdict["outcome"] = "extractive"
                flags.append("extractive")
            else:
                return self._result(query, "refused", REFUSAL, grade=g, web=web_info, flags=flags + ["unsupported"], verifier=verdict, strips=strips)
        r = self._result(query, route_name, answer, grade=g, web=web_info, flags=flags, verifier=verdict, strips=strips)
        r["turn"] = dict(user=qa_user_turn(query, strips), assistant=answer)
        r["topic"] = topic_of(query)
        return r

    def _gen_direct(self, instruction: str, text: str, hist) -> str:
        return clean_output(generate_guarded(self.c.llm, build_direct_prompt(instruction, text, hist), self.cfg.temperature, 600, self.cfg.repeat_penalty))

    def _translate(self, task: Dict[str, str], hist) -> Tuple[str, List[str], Dict[str, Any]]:
        """Translate an English text. (1) A text of 2 or more sentences is translated one sentence at a time (the writer was trained on short outputs: given two sentences it often translates only the first).
        (2) The expected technical terms found in the part go into the instruction ("পরিভাষা: hypotenuse = অতিভুজ"). (3) If the translation uses neither the preferred term nor an accepted
        form, the writer is asked once more, naming the missing terms; the better of the two is kept. Switches for the evaluation: CRAG_DISABLE=chunk, CRAG_DISABLE=glossary."""
        src = task["input"]
        chunks = [src] if guard_off("chunk") else english_chunks(src)
        flags = ["chunked"] if len(chunks) > 1 else []
        parts, hinted, retried = [], False, False
        checker = None if guard_off("transcheck") or current_backend() == "off" else self.c.trans_check
        verdicts, unresolved = set(), []
        suggester = None if guard_off("termsuggest") or guard_off("glossary") or current_backend() == "off" else self.c.term_suggest
        suggested_any = False
        for ch in chunks:
            terms = [] if guard_off("glossary") else expected_terms(ch)
            if suggester is not None:                                      # machine-suggested terms for the technical words the list does not cover
                extra = suggester.suggest(ch, [t[0] for t in terms])
                if extra:
                    terms = terms + extra
                    suggested_any = True
            hinted = hinted or bool(terms)
            instr = f"{task['instruction']} {term_hint(terms)}".strip() if terms else task["instruction"]
            out = self._gen_direct(instr, ch, hist)
            miss = missing_of(terms, fix_terms(out, ch)) if terms else []
            if miss:
                retried = True
                out2 = self._gen_direct(f"{instr} এই শব্দগুলো অবশ্যই ব্যবহার করুন: " + "; ".join(bn for _, bn, _ in miss) + "।", ch, hist)
                if len(missing_of(terms, fix_terms(out2, ch))) < len(miss):
                    out = out2
            if checker is not None and out.strip():                       # the meaning check: the backend model compares the English with the Bangla
                v = checker.check(ch, out)
                if v is None:
                    verdicts.add("transcheck_unavailable")
                elif v["ok"]:
                    verdicts.add("transcheck_ok")
                else:
                    out2 = self._gen_direct(f"{instr} আগের অনুবাদে এই সমস্যা ছিল: {'; '.join(v['problems'])}। মূল অর্থ অপরিবর্তিত রেখে আবার অনুবাদ করুন।", ch, hist)
                    v2 = checker.check(ch, out2) if out2.strip() else None
                    if v2 is not None and (v2["ok"] or len(v2["problems"]) < len(v["problems"])):
                        out = out2; v = v2
                        verdicts.add("transcheck_fixed" if v2["ok"] else "transcheck_improved")
                    else:
                        verdicts.add("transcheck_failed")
                    if not v["ok"]:
                        unresolved.append(dict(english=ch[:120], problems=v["problems"]))
            parts.append(out)
        if hinted:
            flags.append("glossary_hint")
        if retried:
            flags.append("glossary_retry")
        if suggested_any:
            flags.append("termsuggest")
        flags += sorted(verdicts)
        return " ".join(p for p in parts if p), flags, ({"translation_problems": unresolved} if unresolved else {})

    def _direct(self, query: str, task: Dict[str, str], conv: Optional[Conversation] = None) -> Dict[str, Any]:
        """Writing, rewriting, summarising, chat: the user's own text is the material; no facts are claimed."""
        if task["kind"] == "chat":                                       # greetings and thanks: fixed replies, no model
            reply = next(r for pat, r in CANNED if re.search(pat, query))
            r = self._result(query, "direct", reply, flags=["canned"], kind="chat")
            r["turn"] = dict(user=query, assistant=reply)
            return r
        hist = conv.messages() if conv and task["kind"] == "followup" else []
        extra_flags: List[str] = []
        tinfo: Dict[str, Any] = {}
        try:
            if task["kind"] == "document" and task.get("mode") == "translate":
                raw, extra_flags, tinfo = self._translate(task, hist)        # an English text into formal Bangla: expected terms in the instruction, one retry, one sentence at a time, meaning check
            else:
                raw = generate_guarded(self.c.llm, build_direct_prompt(task["instruction"], task["input"], hist), self.cfg.temperature, 600, self.cfg.repeat_penalty)
        except LLMError as e:
            return self._result(query, "error", LLM_DOWN, flags=["writer_down"], verifier=dict(detail=str(e)))
        text = cut_loops(cut_at_stop(clean_output(raw)))
        if task["kind"] in ("write", "general") and not guard_off("cites") and re.search(r"\[[০-৯0-9]+\]", text):      # there are no sources here: a citation mark would point at nothing
            text = re.sub(r"\s*\[[০-৯0-9]+\]", "", text)
            cites_removed = True
        else:
            cites_removed = False
        flags, verifier = ["unchecked"], None
        if not CODE_WORDS.search(query) and mostly_latin(text):               # the system writes Bangla: an English answer is never shown (code requests are the exception)
            return self._result(query, "direct", ENGLISH_BLOCKED, flags=["english_blocked"], kind=task["kind"])
        if cites_removed:
            flags.append("citations_removed")
        review_info = None
        if task["kind"] in ("write", "general") and self.c.reviewer is not None and not guard_off("review") and current_backend() != "off":      # a paragraph from memory: nonsense sentences are marked by the reviewer and dropped
            sents = split_sentences(text)
            rv = self.c.reviewer.review(sents) if len(sents) >= 2 else None
            if rv is not None:
                bad = {b["sentence"] for b in rv["bad"]}
                kept = [s for i, s in enumerate(sents, 1) if i not in bad]
                review_info = dict(provider=rv["provider"], removed=[dict(sentence=sents[b["sentence"] - 1], reason=b["reason"]) for b in rv["bad"]])
                if bad and len(kept) * 2 >= len(sents):
                    text = " ".join(kept)
                    flags.append("review_removed")
                elif bad:
                    flags.append("review_low_quality")                          # more than half of it was marked: kept as written, but flagged
                else:
                    flags.append("review_ok")
            else:
                flags.append("review_failed")
        if task["kind"] in ("general", "write"):
            flags.append("from_model_memory")                            # facts here come from the writer's own memory: nothing was looked up or checked
        if task["kind"] == "followup":                                   # a reshaping of the previous answer: it may not bring in anything new
            prev = conv.texts() if conv else ""
            added = numbers_in(re.sub(r"\[[০-৯]+\]", " ", text)) - numbers_in(re.sub(r"\[[০-৯]+\]", " ", prev)) - numbers_in(query)      # citation numbers are checked separately
            cites = set(re.findall(r"\[([০-৯]+)\]", text)) - set(re.findall(r"\[([০-৯]+)\]", prev))
            if added or cites:
                return self._result(query, "direct", TRANSFORM_BLOCKED, flags=["blocked_new_numbers" if added else "blocked_new_citations"], verifier=dict(new_numbers=sorted(added), new_citations=sorted(cites)), kind="followup")
            flags = ["numbers_only_checked", "followup"]
        if task["kind"] in ("transform", "document"):
            added = numbers_in(text) - numbers_in(task["input"]) - numbers_in(task["instruction"]) - number_words_in(task["input"])      # digits for an English number word (twenty -> ২০) are not new
            if added:
                return self._result(query, "direct", TRANSFORM_BLOCKED, flags=["blocked_new_numbers"], verifier=dict(new_numbers=sorted(added)))
            flags = ["numbers_only_checked"] + extra_flags               # only numbers are checked: the meaning is NOT unless the backend meaning check ran (flags transcheck_*)
            verifier = dict(tinfo) if tinfo else None
            if task["kind"] == "document" and not guard_off("termfix"):   # glossary check: repair known wrong terms, flag expected terms that are absent
                fixed = fix_terms(text, task["input"])
                if fixed != text:
                    text = fixed
                    flags.append("glossary_fixed")
                missing = missing_terms(text, task["input"])
                if missing:
                    flags.append("term_missing")
                    verifier = {**(verifier or {}), "terms_missing": missing}
            added = added_content(text, task["input"])
            if added:
                flags.append("added_content")                            # most of the output's words are not in the user's text: it may have invented content
        r = self._result(query, "direct", text, flags=flags, verifier=verifier, kind=task["kind"])
        if review_info is not None:
            r["review"] = review_info
        r["turn"] = dict(user=direct_user_turn(task["instruction"], task["input"]), assistant=text)
        return r

    # ------------------------------------------------------------------------------------------------------------------
    @staticmethod
    def _result(query: str, route_name: str, answer: str, grade=None, web=None, flags=None, verifier=None, strips=None, kind: str = "qa") -> Dict[str, Any]:
        sources = [s.to_dict() for s in (strips or [])]
        return dict(query=query, kind=kind, answer=answer, route=route_name, grade=(grade.summary() if grade else None), web=web,
                    verifier=verifier, sources=sources, flags=flags or [], unreviewed=any(s.get("tier") == "web_pending" for s in sources))
