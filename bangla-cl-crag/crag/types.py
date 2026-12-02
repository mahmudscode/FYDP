"""Plain records passed between modules (see docs/COMPONENTS.md, "Interfaces that must stay stable")."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional


@dataclass
class Passage:
    id: str
    text: str
    title: str = ""
    source: str = ""
    tier: str = "curated"          # verified | curated | bulk | web_pending
    url: str = ""
    text_en: str = ""              # English original when `text` is a machine translation
    score: float = 0.0             # retrieval or rerank score, filled in by the stage that computed it
    lead: bool = False             # the first passage of an encyclopedia article (its lead, which usually defines the topic)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class Strip:
    """The kept sentences of one passage, in original order. This is what the writer sees and the verifier checks against."""
    passage_id: str
    text: str
    tier: str = "curated"
    title: str = ""
    url: str = ""
    text_en: str = ""
    score: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


CORRECT, AMBIGUOUS, INCORRECT = "correct", "ambiguous", "incorrect"


@dataclass
class Grade:
    outcome: str                                  # correct | ambiguous | incorrect
    p_top: float = 0.0                            # best raw reranker probability
    coverage: float = 0.0                         # share of the question's content words in the best passage
    definition_ok: Optional[bool] = None          # None = not a definition question
    verified_hit: bool = False
    key_missing: List[str] = field(default_factory=list)     # rare question words that the best evidence does not contain
    strong: List[Passage] = field(default_factory=list)      # verified passages that matched strongly: when present they are the ONLY sources
    ranked: List[Passage] = field(default_factory=list)
    reason: str = ""

    def summary(self) -> Dict[str, Any]:
        return dict(outcome=self.outcome, p_top=round(self.p_top, 3), coverage=round(self.coverage, 3),
                    definition_ok=self.definition_ok, verified_hit=self.verified_hit, key_missing=self.key_missing, reason=self.reason)
