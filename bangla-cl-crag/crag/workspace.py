"""Document workspace (the NotebookLM way): the user uploads documents and every answer is written from THOSE documents only.

No knowledge base, no web, no write-back: the uploaded text lives in memory for the session, is never stored in `web_pending`, and is never sent
to a network service. Same checks as everywhere else: a sentence the documents do not support is dropped, and when they say nothing about the
question the answer is the fixed refusal. Citations name the document (the source card shows the file name and the chunk).
Readers: .txt .md (UTF-8), .docx (standard library only), .pdf (needs `pip install pypdf`; scanned PDFs without a text layer give no text).
"""
from __future__ import annotations

import io
import re
import zipfile
from dataclasses import dataclass, field
from typing import Dict, List, Optional
from xml.etree import ElementTree as ET

from .config import CFG, Config
from .grader import LexicalReranker, Reranker
from .normalize import chunk
from .pipeline import Components, CRAGPipeline
from .retriever import HybridRetriever, InMemoryBM25
from .types import Passage

MAX_DOC_CHARS = 2_000_000                     # about 400k Bangla words: refuse bigger files instead of freezing the machine
TIER = "user"


class WorkspaceError(ValueError):
    pass


def extract_text(filename: str, data: bytes) -> str:
    name = filename.lower()
    if name.endswith((".txt", ".md")):
        for enc in ("utf-8-sig", "utf-16"):
            try:
                return data.decode(enc)
            except UnicodeError:
                continue
        raise WorkspaceError("the text file is not UTF-8")
    if name.endswith(".docx"):
        try:
            with zipfile.ZipFile(io.BytesIO(data)) as z:
                root = ET.fromstring(z.read("word/document.xml"))
        except (zipfile.BadZipFile, KeyError, ET.ParseError) as e:
            raise WorkspaceError("not a valid .docx file") from e
        ns = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
        paras = ["".join(t.text or "" for t in p.iter(ns + "t")) for p in root.iter(ns + "p")]
        return "\n".join(p for p in paras if p.strip())
    if name.endswith(".pdf"):
        try:
            from pypdf import PdfReader
        except ImportError as e:
            raise WorkspaceError("reading PDF needs: pip install pypdf") from e
        try:
            text = "\n".join((pg.extract_text() or "") for pg in PdfReader(io.BytesIO(data)).pages)
        except Exception as e:                                           # pypdf raises many kinds of errors on damaged files
            raise WorkspaceError("could not read the PDF") from e
        if not text.strip():
            raise WorkspaceError("the PDF has no text layer (a scan?); OCR is not part of this system")
        return text
    raise WorkspaceError("supported files: .txt .md .docx .pdf")


@dataclass
class Workspace:
    cfg: Config = field(default_factory=lambda: CFG)
    docs: Dict[str, List[Passage]] = field(default_factory=dict)
    _index: Optional[InMemoryBM25] = None

    def add(self, name: str, text: str) -> int:
        """Add (or replace) a document; returns the number of chunks. Raises WorkspaceError for empty or oversized text."""
        text = text.replace("\x00", "")
        if len(text) > MAX_DOC_CHARS:
            raise WorkspaceError("the document is too large")
        pieces = chunk(text)                   # chunk() cleans and splits on । ? ! itself
        if not pieces:
            raise WorkspaceError("no text found in the document")
        self.docs[name] = [Passage(id=f"doc:{name}:{i + 1}", text=p, title=f"{name} · অংশ {i + 1}", source=name, tier=TIER) for i, p in enumerate(pieces)]
        self._index = None
        return len(pieces)

    def add_file(self, filename: str, data: bytes) -> int:
        return self.add(filename, extract_text(filename, data))

    def remove(self, name: str) -> bool:
        self._index = None
        return self.docs.pop(name, None) is not None

    def passages(self) -> List[Passage]:
        return [p for ps in self.docs.values() for p in ps]

    def summary(self) -> List[Dict[str, object]]:
        return [dict(name=n, chunks=len(ps), words=sum(len(p.text.split()) for p in ps)) for n, ps in self.docs.items()]

    def pipeline(self, llm, reranker: Optional[Reranker] = None, nli=None) -> CRAGPipeline:
        """A pipeline that sees only this workspace: no web, no pending store, out-of-scope words do not block (a document can be about anything)."""
        self._index = self._index or InMemoryBM25(self.passages())
        retriever = HybridRetriever(extras=[self._index], cfg=self.cfg)
        p = CRAGPipeline(Components(retriever, reranker or LexicalReranker(), llm, None, None, nli), self.cfg)
        p.docs_only = True
        return p
