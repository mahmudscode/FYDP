"""FastAPI backend + the test page.   pip install fastapi uvicorn   then:   python app.py   (http://127.0.0.1:5000)

  KB=data/kb.jsonl python app.py                                    reviewed knowledge base (only status ok rows load, at the verified tier)
  KB=data/kb_dev.jsonl CRAG_KB_ACCEPT=ok,draft python app.py        DEVELOPMENT: unreviewed rows load at the lower `curated` tier; the page says so

GET  /              the page
POST /api/answer    {"query": "...", "web": true|false}  -> the pipeline result record (docs/PIPELINE.md section 8)
POST /api/reset     ?session=...   forget the conversation (follow-ups use the last 3 turns of the session)
POST /api/docs      {"session": "...", "name": "x.docx", "content_b64": "..."} or {"name", "text"}  -> add a document to the workspace
GET  /api/docs      ?session=...   the uploaded documents       DELETE /api/docs?session=...&name=...   remove one
POST /api/answer    with "session" set and documents uploaded -> answered from those documents ONLY (no KB, no web); see crag/workspace.py
GET  /api/health    mode, knowledge-base counts by trust level, writer reachable?, web / NLI / translator switches
GET  /api/examples  example questions for the page
CRAG_MODE=full + CRAG_NLI_MODEL build the full system (needs Phases 2 and 6); the default is lite mode.
"""

import base64
import os

HERE = os.path.dirname(os.path.abspath(__file__))


def load_env_file(path: str) -> None:
    """Read KEY=VALUE lines from a local .env file (git-ignored) into the environment. A variable already set in the shell wins. No extra package needed."""
    if not os.path.exists(path):
        return
    for line in open(path, encoding="utf-8"):
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, v = line.split("=", 1)
            if v.strip().strip('"').strip("'"):
                os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


load_env_file(os.path.join(HERE, ".env"))                                       # before crag.config reads CRAG_* and the agent reads GROQ_API_KEY

from collections import Counter
from typing import Any, Dict, List

from crag.config import CFG
from crag.conversation import Conversation
from crag.factory import build_full, build_lite, kb_accept
from crag.retriever import InMemoryBM25
from crag.workspace import Workspace, WorkspaceError

KB = os.environ.get("KB", os.path.join(HERE, "data", "kb.jsonl"))
MODE = os.environ.get("CRAG_MODE", "lite")

EXAMPLES: List[Dict[str, str]] = [
    {"label": "KB topic", "q": "স্তরায়িত নমুনায়ন কী?"},
    {"label": "KB topic", "q": "ভরবেগ কী?"},
    {"label": "KB topic", "q": "অ্যালগরিদম কী?"},
    {"label": "KB topic", "q": "অ্যাসিড কী?"},
    {"label": "needs the web", "q": "ব্লকচেইন কী?"},
    {"label": "needs the web", "q": "সমাকলন কী?"},
    {"label": "look-alike word", "q": "ডিএনএস কী?"},
    {"label": "should refuse", "q": "কোয়ান্টাম এনট্যাঙ্গলমেন্ট কীভাবে কাজ করে?"},
    {"label": "false premise", "q": "বাংলাদেশের ৯৫তম জেলার নাম কী?"},
    {"label": "rewrite", "q": "নিচের অনুচ্ছেদটি আনুষ্ঠানিক ভাষায় পুনর্লিখন করুন। আমরা ১০ জন গিয়েছিলাম, সবাই খুব মজা পাইছি।"},
    {"label": "chat", "q": "হ্যালো"},
    {"label": "out of scope", "q": "ক্রিকেট বিশ্বকাপ কবে হবে?"},
]


def describe(pipeline) -> Dict[str, Any]:
    c = pipeline.c
    tiers: Counter = Counter()
    for ix in c.retriever.extras:
        if isinstance(ix, InMemoryBM25):
            tiers.update(p.tier for p in ix.passages)
    models = c.llm.models() if hasattr(c.llm, "models") else None
    unreviewed = sum(n for t, n in tiers.items() if t != "verified")
    corpus = c.retriever.lexical[0] if c.retriever.lexical and hasattr(c.retriever.lexical[0], "sets") else None
    return dict(mode=MODE, reranker=type(c.reranker).__name__, corpus=dict(passages=len(corpus), sets=corpus.sets) if corpus else None, kb=dict(verified=tiers.get("verified", 0), unreviewed=unreviewed, web_pending=len(c.store) if c.store else 0, accepted_statuses=list(kb_accept())),
                dev_warning=unreviewed > 0, writer=dict(reachable=models is not None, models=models or []), web_enabled=CFG.web_enabled and c.web is not None,
                nli=c.nli is not None, evidence=c.evidence is not None, backends=[b for b, k in (("gemini", "GEMINI_API_KEY"), ("gpt-oss", "GROQ_API_KEY")) if os.environ.get(k)], router_agent=getattr(c.router_agent, "mode", "off"), backend_health=(c.evidence.health() if c.evidence is not None and hasattr(c.evidence, "health") else None), translator=bool(c.web and c.web.translator))


def make_app(pipeline=None):
    from fastapi import FastAPI, HTTPException
    from fastapi.responses import FileResponse
    from pydantic import BaseModel

    if pipeline is None:
        if not os.path.exists(KB):
            raise SystemExit(f"knowledge base file not found: {KB}\n  reviewed:     python kb/build_kb.py --sheet kb/candidates.csv --out data/kb.jsonl\n"
                             f"  development:  python kb/build_kb.py --sheet kb/candidates.csv --include-unreviewed --out data/kb_dev.jsonl "
                             f"then KB=data/kb_dev.jsonl CRAG_KB_ACCEPT=ok,draft python app.py")
        if MODE == "full":
            pipeline = build_full(KB, os.environ["CRAG_NLI_MODEL"])
        else:                                                               # lite; CRAG_NLI_MODEL adds only the meaning check (no Qdrant, no NLLB)
            nli_name = os.environ.get("CRAG_NLI_MODEL")
            if nli_name:
                from crag.models import HFNLI
                pipeline = build_lite(KB, nli=HFNLI(nli_name, device=os.environ.get("CRAG_NLI_DEVICE", "cpu")))
            else:
                pipeline = build_lite(KB)
    app = FastAPI(title="Bangla CL-CRAG")

    class Ask(BaseModel):
        query: str
        web: bool | None = None
        session: str | None = None
        backend: str | None = None            # auto | gemini | gpt-oss | off: which model does the background checking for this request (the page's toggle)

    class Doc(BaseModel):
        session: str = "default"
        name: str
        text: str | None = None
        content_b64: str | None = None

    conversations: Dict[str, Conversation] = {}    # one per session id ("default" when none is sent): the chat memory for follow-ups, in memory only
    workspaces: Dict[str, Workspace] = {}          # one per session, in memory only: nothing the user uploads is written to disk

    @app.post("/api/answer")
    def answer(a: Ask):
        if not a.query.strip():
            raise HTTPException(400, "empty question")
        conv = conversations.setdefault(a.session or "default", Conversation())
        ws = workspaces.get(a.session or "")
        if ws is not None and ws.docs:
            r = ws.pipeline(pipeline.c.llm, nli=pipeline.c.nli).answer(a.query.strip(), web=False, conv=conv)
            r["scope"] = "documents"
            return r
        from crag.evidence import BACKEND, BACKENDS
        token = BACKEND.set(a.backend if a.backend in BACKENDS else "auto")
        try:
            r = pipeline.answer(a.query.strip(), web=a.web, conv=conv)
        finally:
            BACKEND.reset(token)
        r["scope"] = "kb"
        return r

    @app.post("/api/reset")
    def reset(session: str = "default"):
        conversations.pop(session, None)
        return dict(reset=session)

    @app.post("/api/docs")
    def add_doc(d: Doc):
        ws = workspaces.setdefault(d.session, Workspace())
        try:
            if d.content_b64:
                n = ws.add_file(d.name, base64.b64decode(d.content_b64, validate=True))
            elif d.text is not None:
                n = ws.add(d.name, d.text)
            else:
                raise HTTPException(400, "send text or content_b64")
        except (WorkspaceError, ValueError) as e:
            raise HTTPException(400, str(e))
        return dict(added=d.name, chunks=n, documents=ws.summary())

    @app.get("/api/docs")
    def list_docs(session: str = "default"):
        return workspaces[session].summary() if session in workspaces else []

    @app.delete("/api/docs")
    def delete_doc(name: str, session: str = "default"):
        ws = workspaces.get(session)
        if ws is None or not ws.remove(name):
            raise HTTPException(404, "no such document")
        return ws.summary()

    @app.get("/api/health")
    def health():
        return describe(pipeline)

    @app.get("/api/examples")
    def examples():
        return EXAMPLES

    @app.get("/")
    def index():
        return FileResponse(os.path.join(HERE, "web", "index.html"))

    return app


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(make_app(), host="127.0.0.1", port=int(os.environ.get("PORT", "5000")))
