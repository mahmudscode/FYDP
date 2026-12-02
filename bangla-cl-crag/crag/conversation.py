"""Conversation memory for follow-ups ("সংক্ষেপে দুই বাক্যে লিখুন", "এর প্রকারভেদ কী?").

The writer was trained on multi-turn chats in which the EARLIER turns are exactly what the model saw then: the first user turn holds the sources block
and the request, the assistant turn holds the answer, and the follow-up is a plain user turn (v6 families multi_turn_shorter / _clarify / _greeting /
_thanks). So a turn stores the exact user text that was sent to the model, not the question as typed. Refusals and errors are not stored.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List

from .normalize import content_terms, words

PRONOUNS = {"এর", "এটি", "এটা", "এগুলো", "এগুলোর", "এই", "ইহার", "তার", "তাদের", "ওর", "সেটি", "সেটা", "তা"}
GENERIC = {"প্রকারভেদ", "সুবিধা", "অসুবিধা", "ব্যবহার", "উদাহরণ", "বৈশিষ্ট্য", "সীমাবদ্ধতা", "কার্যপদ্ধতি", "গুরুত্ব", "প্রয়োগ", "উপাদান", "ধাপ", "ধাপগুলো", "সংজ্ঞা"}


@dataclass
class Conversation:
    max_turns: int = 3                 # earlier turns the writer gets; more would not fit a 2048-token window with sources
    max_chars: int = 5000
    turns: List[Dict[str, str]] = field(default_factory=list)

    def add(self, user: str, assistant: str, topic: str = "") -> None:
        self.turns.append(dict(user=user, assistant=assistant, topic=topic))
        del self.turns[: -self.max_turns * 3]                      # keep a little more than is sent, for last_topic

    def messages(self) -> List[Dict[str, str]]:
        """The last turns as chat messages, oldest dropped first when they are too long."""
        use = self.turns[-self.max_turns:]
        while use and sum(len(t["user"]) + len(t["assistant"]) for t in use) > self.max_chars:
            use = use[1:]
        return [m for t in use for m in (dict(role="user", content=t["user"]), dict(role="assistant", content=t["assistant"]))]

    @property
    def last_topic(self) -> str:
        return next((t["topic"] for t in reversed(self.turns) if t.get("topic")), "")

    def last_answer(self) -> str:
        return self.turns[-1]["assistant"] if self.turns else ""

    def texts(self) -> str:
        return " ".join(t["user"] + " " + t["assistant"] for t in self.turns[-self.max_turns:])

    def clear(self) -> None:
        self.turns.clear()


def condense(query: str, conv: "Conversation | None") -> str:
    """A question that lost its topic ("এর প্রকারভেদ কী?") gets the last topic back, so retrieval can find it. Unchanged when it has its own topic."""
    if conv is None or not conv.last_topic:
        return query
    own = [t for t in content_terms(query, drop_question_words=True) if t not in GENERIC]
    has_pronoun = any(w in PRONOUNS for w in words(query))
    return f"{conv.last_topic} {query}" if (has_pronoun and len(own) <= 1) or not own else query


def topic_of(query: str) -> str:
    """The topic words of a question, without question words, pronouns and generic aspect words (stored as the conversation's topic)."""
    from .web_fallback import topic_words
    return " ".join(w for w in topic_words(query) if w not in PRONOUNS and w not in GENERIC)
