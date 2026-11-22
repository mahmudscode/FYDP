"""Web Application Server for Rag_llm Interactive Chat UI.

Serves the modern frontend and handles:
  - GET  /              -> Serves index.html
  - POST /api/rag_chat  -> RAG + LM Studio pipeline
  - POST /api/pure_chat -> Pure LM Studio baseline (No RAG)
  - GET  /api/health    -> Health check & index status
"""

import os
import sys
import json
import asyncio
from http.server import HTTPServer, SimpleHTTPRequestHandler
from typing import Optional, Dict, Any

WEB_DIR = os.path.dirname(os.path.abspath(__file__))
RAG_LLM_DIR = os.path.dirname(WEB_DIR)
PROJECT_ROOT = os.path.dirname(RAG_LLM_DIR)

for path in [PROJECT_ROOT, RAG_LLM_DIR]:
    if path not in sys.path:
        sys.path.insert(0, path)

import httpx
from Rag_llm.src.retrieval.bm25 import BM25Index
from Rag_llm.src.retrieval.hybrid import HybridRetriever
from Rag_llm.src.generation.generator import GroundedRAGGenerator
from Rag_llm.src.generation.llm_client import LocalLLMClient

# Global generator instance
_GENERATOR: Optional[GroundedRAGGenerator] = None

def get_rag_generator() -> GroundedRAGGenerator:
    global _GENERATOR
    if _GENERATOR is None:
        idx_candidates = [
            os.path.join(RAG_LLM_DIR, "indices", "bm25_nctb_wiki.json.gz"),
            os.path.join(RAG_LLM_DIR, "indices", "bm25_default.json.gz")
        ]
        chosen = None
        for cand in idx_candidates:
            if os.path.exists(cand):
                chosen = cand
                break

        if chosen:
            print(f"Web UI loading retrieval index: {chosen}...")
            bm25 = BM25Index.load(chosen)
            retriever = HybridRetriever(bm25_index=bm25)
            llm_client = LocalLLMClient(base_url="http://localhost:1234/v1", model_name="fydp-stage2-bn")
            _GENERATOR = GroundedRAGGenerator(retriever=retriever, llm_client=llm_client)
        else:
            print("Warning: No index found, using empty retriever.")
            retriever = HybridRetriever()
            _GENERATOR = GroundedRAGGenerator(retriever=retriever)
    return _GENERATOR

class RAGWebHandler(SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        static_dir = os.path.join(WEB_DIR, "static")
        super().__init__(*args, directory=static_dir, **kwargs)

    def _send_json(self, status: int, data: Dict[str, Any]):
        body = json.dumps(data, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == "/" or self.path == "/index.html":
            index_path = os.path.join(WEB_DIR, "static", "index.html")
            with open(index_path, "rb") as f:
                content = f.read()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(content)))
            self.end_headers()
            self.wfile.write(content)
        elif self.path == "/api/health":
            self._send_json(200, {"status": "ok", "service": "Rag_llm Web UI"})
        else:
            super().do_GET()

    def do_POST(self):
        content_length = int(self.headers.get("Content-Length", 0))
        post_data = self.rfile.read(content_length).decode("utf-8")
        try:
            req_json = json.loads(post_data) if post_data else {}
        except json.JSONDecodeError:
            self._send_json(400, {"error": "Invalid JSON format"})
            return

        query = req_json.get("query", "").strip()
        top_k = int(req_json.get("top_k", 3))

        if not query:
            self._send_json(400, {"error": "Please provide a query."})
            return

        gen = get_rag_generator()

        if self.path == "/api/rag_chat":
            # 1. Full Grounded RAG Generation
            try:
                result = gen.answer_query_sync(query, top_k=top_k)
                self._send_json(200, {
                    "query": query,
                    "answer": result["answer"],
                    "citations": result["citations"],
                    "passages": result["passages"],
                    "is_abstained": result["is_abstained"]
                })
            except Exception as e:
                self._send_json(500, {"error": f"RAG Error: {str(e)}"})

        elif self.path == "/api/pure_chat":
            # 2. Pure Model Generation without RAG (Parametric baseline)
            try:
                prompt = f"### নির্দেশ:\nপ্রশ্নের সংক্ষিপ্ত ও স্পষ্ট উত্তর দিন।\n\n### ইনপুট:\n{query}\n\n### উত্তর:\n"
                url = "http://localhost:1234/v1/completions"
                payload = {
                    "model": "fydp-stage2-bn",
                    "prompt": prompt,
                    "temperature": 0.2,
                    "max_tokens": 1400,
                    "stop": ["### নির্দেশ:", "### ইনপুট:"]
                }
                with httpx.Client(timeout=45.0) as client:
                    resp = client.post(url, json=payload)
                    resp.raise_for_status()
                    answer = resp.json()["choices"][0]["text"].strip()
                self._send_json(200, {
                    "query": query,
                    "answer": answer,
                    "citations": [],
                    "passages": []
                })
            except Exception as e:
                self._send_json(500, {"error": f"LM Studio Error: {str(e)}"})
        else:
            self._send_json(404, {"error": "API endpoint not found."})

    def log_message(self, format, *args):
        # Quiet logger
        pass

def start_server(port: int = 5000):
    server = HTTPServer(("0.0.0.0", port), RAGWebHandler)
    print(f"============================================================")
    print(f"🚀 Rag_llm Web UI is running on: http://localhost:{port}")
    print(f"Connected to LM Studio (port: 1234)")
    print(f"============================================================")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nWeb server stopped.")

if __name__ == "__main__":
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 5000
    start_server(port)
