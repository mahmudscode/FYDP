"""Grounded End-to-End RAG Generator for Bangla Academic Question Answering."""

import asyncio
from typing import Dict, Any, List, Optional
from Rag_llm.src.retrieval.hybrid import HybridRetriever
from Rag_llm.src.generation.prompt_builder import build_rag_prompt
from Rag_llm.src.generation.llm_client import LocalLLMClient
from Rag_llm.src.generation.citation_parser import validate_citations
from Rag_llm.src.evaluation.metrics import evaluate_abstention

class GroundedRAGGenerator:
    def __init__(
        self,
        retriever: HybridRetriever,
        llm_client: Optional[LocalLLMClient] = None
    ):
        self.retriever = retriever
        self.llm_client = llm_client or LocalLLMClient()

    async def answer_query(
        self,
        query: str,
        top_k: int = 5,
        temperature: float = 0.2,
        max_tokens: int = 1400
    ) -> Dict[str, Any]:
        """Runs full RAG pipeline: retrieval -> prompting -> generation -> citation audit."""
        # 1. Retrieve evidence passages
        retrieved_passages = self.retriever.retrieve(query, top_k=top_k)

        if not retrieved_passages:
            return {
                "query": query,
                "answer": "প্রদত্ত তথ্যে এর উত্তর পাওয়া যায়নি। কোনো প্রাসঙ্গিক অনুচ্ছেদ খুঁজে পাওয়া যায়নি।",
                "citations": [],
                "passages": [],
                "is_abstained": True,
                "citation_audit": {"is_grounded": True, "valid_citations": []}
            }

        # 2. Build Stage 2 formatted prompt
        prompt = build_rag_prompt(query, retrieved_passages)

        # 3. Call local LLM
        try:
            raw_answer = await self.llm_client.generate_completion(
                prompt=prompt,
                temperature=temperature,
                max_tokens=max_tokens
            )
        except Exception as e:
            # If LM Studio is not active, return a clear diagnostic answer with the retrieved passages
            raw_answer = (
                f"[LM Studio সংযোগ ত্রুটি: {str(e)}]\n\n"
                f"উদ্ধৃত তথ্যের সারসংক্ষেপ:\n"
                + "\n".join([f"[{i+1}] {p.get('title')}: {p.get('text')[:120]}..." for i, p in enumerate(retrieved_passages)])
            )

        # 4. Audit citations and abstention
        citation_audit = validate_citations(raw_answer, len(retrieved_passages))
        is_abstained = evaluate_abstention(raw_answer)

        # 5. Format structured response
        return {
            "query": query,
            "answer": raw_answer,
            "citations": citation_audit.get("valid_citations", []),
            "passages": retrieved_passages,
            "is_abstained": is_abstained,
            "citation_audit": citation_audit
        }

    def answer_query_sync(self, query: str, top_k: int = 5, temperature: float = 0.2, max_tokens: int = 1400) -> Dict[str, Any]:
        """Synchronous wrapper for answer_query."""
        return asyncio.run(self.answer_query(query, top_k=top_k, temperature=temperature, max_tokens=max_tokens))
