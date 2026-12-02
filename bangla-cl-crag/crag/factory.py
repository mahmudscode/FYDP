"""Wires the pipeline.

  build_lite(kb_path)   Runs end to end with NO heavy model except the writer: the verified KB in an in-memory BM25, coverage-based
                        grading, lexical verification, Bangla-Wikipedia-only web route. For development, tests and the first demo
                        of the flow. Its grading and verification are weaker than the full system and it says so in the result
                        (`verifier.mode = lexical`).
  build_full(...)       bge-reranker + NLI + NLLB translator + (Phase 2) big stores. Needs the downloads and the indices.
"""
from __future__ import annotations

import csv
import json
import os
from typing import List, Optional, Tuple

from .agent import make_agent
from .evidence import make_evidence_agent, make_llm_chain
from .outline import make_outline_agent
from .reviewer import make_reviewer
from .search_help import make_search_helper
from .translation_check import make_translation_checker
from .term_suggest import make_term_suggester
from .router_agent import make_router_agent
from .config import CFG, Config
from .generator import LMStudioClient
from .grader import LexicalReranker
from .memory_updater import PendingStore
from .pipeline import Components, CRAGPipeline
from .research import ResearchQueue
from .retriever import HybridRetriever, InMemoryBM25
from .types import Passage
from .web_fallback import WebCorrector

DEFAULT_QUEUE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "research_queue.jsonl")
DEFAULT_PENDING = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "web_pending.jsonl")


def load_kb(path: str, tier: str = "verified", accept: Tuple[str, ...] = ("ok",)) -> List[Passage]:
    """jsonl (one {id,title,text,source?,url?,status?} per line) or csv with the same columns.
    By default only `ok` (person-reviewed) entries load, at the `verified` tier. `accept` can add `draft` / `check` for DEVELOPMENT ONLY
    (set CRAG_KB_ACCEPT=ok,check,draft): those rows load at the lower `curated` tier, so they never get the verified weight or the
    verified-only rule, and the result never claims they were reviewed."""
    rows = []
    if path.endswith(".csv"):
        rows = list(csv.DictReader(open(path, encoding="utf-8-sig")))
    else:
        rows = [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]
    out = []
    for i, r in enumerate(rows):
        st = str(r.get("status", "ok")).strip().lower()
        if st in accept:
            out.append(Passage(str(r.get("id", i)), r["text"], r.get("title", ""), r.get("source", "kb"), tier if st == "ok" else "curated", r.get("url", "")))
    return out


def kb_accept() -> Tuple[str, ...]:
    return tuple(s.strip().lower() for s in os.environ.get("CRAG_KB_ACCEPT", "ok").split(",") if s.strip())


def make_reranker():
    """CRAG_RERANKER=<folder or model name> turns on the real cross-encoder (bge-reranker-v2-m3); CRAG_RERANKER_DEVICE=cpu|cuda (default cpu: the GPU belongs to the
    writer). Without it the word-overlap stand-in is used."""
    spec = os.environ.get("CRAG_RERANKER", "")
    if not spec:
        return LexicalReranker()
    from .models import BgeReranker
    return BgeReranker(spec, device=os.environ.get("CRAG_RERANKER_DEVICE", "cpu"))


def corpus_index(path: Optional[str] = None):
    """The disk index over rag_corpus (crag/corpus_index.py) if it has been built, else None. CRAG_CORPUS_INDEX=<path> overrides, an empty value switches it off."""
    from .corpus_index import DEFAULT_DB, CorpusIndex
    path = os.environ.get("CRAG_CORPUS_INDEX", DEFAULT_DB) if path is None else path
    return CorpusIndex(path) if path and os.path.exists(path) else None


def build_lite(kb_path: str, pending_path: str = DEFAULT_PENDING, cfg: Config = CFG, llm=None, corpus_path: Optional[str] = None, nli=None) -> CRAGPipeline:
    """`nli`: an NLI model (crag.models.HFNLI) to add the meaning check to lite mode; None keeps the word-overlap check only."""
    store = PendingStore(pending_path)
    corpus = corpus_index(corpus_path)
    kb = load_kb(kb_path, accept=kb_accept())
    dense = []
    if os.environ.get("CRAG_DENSE") == "1":                       # bge-m3 vectors of the KB, in memory (crag/stores.LocalDense); the first run encodes the KB on the CPU and caches it
        from .stores import LocalDense
        dense = [LocalDense(kb, cache_path=os.path.splitext(kb_path)[0] + ".dense.npz")]
    retriever = HybridRetriever(lexical=[corpus] if corpus else [], dense=dense, extras=[InMemoryBM25(kb), store], cfg=cfg)
    chain = make_llm_chain()                                      # one provider chain (and one rate-limit memory) for the evidence, router, search-help and outline steps
    return CRAGPipeline(Components(retriever, make_reranker(), llm or LMStudioClient(cfg), store, WebCorrector(None, cfg=cfg), nli, ResearchQueue(DEFAULT_QUEUE), agent=make_agent(), evidence=make_evidence_agent(chain), router_agent=make_router_agent(chain),
                                   search_help=make_search_helper(chain), outline=make_outline_agent(chain), reviewer=make_reviewer(chain), trans_check=make_translation_checker(chain), term_suggest=make_term_suggester(chain)), cfg)


def build_full(kb_path: str, nli_model: str, pending_path: str = DEFAULT_PENDING, cfg: Config = CFG, llm=None) -> CRAGPipeline:
    """Needs: bge-reranker-v2-m3, an NLI model chosen in Phase 6, NLLB, and the Phase 2 stores (CompactBM25 + QdrantDense)."""
    from .models import BgeReranker, HFNLI
    from .stores import CompactBM25, QdrantDense
    from .translator import Glossary, NLLBTranslator
    store = PendingStore(pending_path)
    glossary = Glossary(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "term_fixes.tsv"))
    retriever = HybridRetriever(lexical=[CompactBM25(os.environ["CRAG_BM25_PATH"])], dense=[QdrantDense()],
                                extras=[InMemoryBM25(load_kb(kb_path, accept=kb_accept())), store], cfg=cfg)
    return CRAGPipeline(Components(retriever, BgeReranker(), llm or LMStudioClient(cfg), store,
                                   WebCorrector(NLLBTranslator(cfg, glossary), cfg=cfg), HFNLI(nli_model), ResearchQueue(DEFAULT_QUEUE), evidence=make_evidence_agent(), router_agent=make_router_agent()), cfg)
