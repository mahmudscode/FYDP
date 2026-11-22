"""Lightweight REST API server for Rag_llm using standard library http.server.

Requires zero third-party packages, running seamlessly on any local environment.
Supports:
  - GET  /health   -> Health status check
  - POST /retrieve -> Diagnostic passage retrieval with stemming & term expansion
  - POST /query    -> Grounded RAG question answering with citation validation
"""

import os
import sys
import json
from http.server import HTTPServer, BaseHTTPRequestHandler
from typing import Optional, Dict, Any

API_DIR = os.path.dirname(os.path.abspath(__file__))
RAG_LLM_DIR = os.path.dirname(os.path.dirname(API_DIR))
PROJECT_ROOT = os.path.dirname(RAG_LLM_DIR)

for path in [PROJECT_ROOT, RAG_LLM_DIR]:
    if path not in sys.path:
        sys.path.insert(0, path)

from Rag_llm.src.retrieval.bangla_stemmer import tokenize_and_stem
from Rag_llm.src.retrieval.term_expander import expand_query_terms
from Rag_llm.src.retrieval.bm25 import BM25Index
from Rag_llm.src.retrieval.hybrid import HybridRetriever
from Rag_llm.src.generation.generator import GroundedRAGGenerator

_GENERATOR: Optional[GroundedRAGGenerator] = None

def get_generator() -> GroundedRAGGenerator:
    global _GENERATOR
    if _GENERATOR is None:
        # Check both combined and default index
        idx_candidates = [
            os.path.join(RAG_LLM_DIR, "indices", "bm25_nctb_wiki.json.gz"),
            os.path.join(RAG_LLM_DIR, "indices", "bm25_default.json.gz"),
        ]
        chosen_index = None
        for cand in idx_candidates:
            if os.path.exists(cand):
                chosen_index = cand
                break

        if chosen_index:
            print(f"API Server loading index from {chosen_index}...")
            bm25 = BM25Index.load(chosen_index)
            retriever = HybridRetriever(bm25_index=bm25)
            _GENERATOR = GroundedRAGGenerator(retriever=retriever)
        else:
            print("Warning: No index found. Running empty retriever.")
            retriever = HybridRetriever()
            _GENERATOR = GroundedRAGGenerator(retriever=retriever)
    return _GENERATOR

class RAGRequestHandler(BaseHTTPRequestHandler):
    def _send_json(self, status: int, data: Dict[str, Any]):
        body = json.dumps(data, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == "/health":
            self._send_json(200, {"status": "ok", "service": "Rag_llm"})
        else:
            self._send_json(404, {"error": "Endpoint not found"})

    def do_POST(self):
        content_length = int(self.headers.get("Content-Length", 0))
        post_data = self.rfile.read(content_length).decode("utf-8")
        try:
            req_json = json.loads(post_data) if post_data else {}
        except json.JSONDecodeError:
            self._send_json(400, {"error": "Invalid JSON"})
            return

        query = req_json.get("query", "").strip()
        top_k = int(req_json.get("top_k", 5))

        if not query:
            self._send_json(400, {"error": "Missing 'query' in request body"})
            return

        gen = get_generator()

        if self.path == "/retrieve":
            stemmed = tokenize_and_stem(query)
            expanded = expand_query_terms(query)
            passages = gen.retriever.retrieve(query, top_k=top_k)
            self._send_json(200, {
                "query": query,
                "stemmed_tokens": stemmed,
                "expanded_terms": expanded,
                "passages": passages
            })
        elif self.path == "/query":
            temp = float(req_json.get("temperature", 0.2))
            max_tokens = int(req_json.get("max_tokens", 1400))
            result = gen.answer_query_sync(query, top_k=top_k, temperature=temp, max_tokens=max_tokens)
            self._send_json(200, result)
        else:
            self._send_json(404, {"error": "Endpoint not found"})

    def log_message(self, format, *args):
        # Suppress noisy access logs
        pass

def run_server(port: int = 8000):
    server = HTTPServer(("0.0.0.0", port), RAGRequestHandler)
    print(f"Rag_llm API server listening on http://0.0.0.0:{port}...")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nServer stopped.")

if __name__ == "__main__":
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 8000
    run_server(port)
