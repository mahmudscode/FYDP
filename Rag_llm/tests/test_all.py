"""Comprehensive test suite for the Rag_llm pipeline."""

import unittest
import os
import sys

# Ensure root is in path
ROOT_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from Rag_llm.src.retrieval.bangla_stemmer import strip_bangla_suffix, tokenize_and_stem
from Rag_llm.src.retrieval.term_expander import expand_query_terms
from Rag_llm.src.retrieval.bm25 import BM25Index
from Rag_llm.src.retrieval.hybrid import HybridRetriever
from Rag_llm.src.generation.prompt_builder import build_rag_prompt, to_bn_digit
from Rag_llm.src.generation.citation_parser import parse_citations, validate_citations
from Rag_llm.src.evaluation.metrics import evaluate_abstention, compute_recall_at_k, compute_mrr

class TestRagPipeline(unittest.TestCase):

    def test_01_stemmer(self):
        """Tests Bangla inflection suffix removal."""
        self.assertEqual(strip_bangla_suffix("ত্বরণের"), "ত্বরণ")
        self.assertEqual(strip_bangla_suffix("বলকে"), "বল")
        self.assertEqual(strip_bangla_suffix("সূত্রটি"), "সূত্র")
        self.assertEqual(strip_bangla_suffix("মুক্তিযুদ্ধে"), "মুক্তিযুদ্ধ")
        self.assertEqual(strip_bangla_suffix("বস্তুগুলোর"), "বস্তু")

        tokens = tokenize_and_stem("ত্বরণের একক কি এবং নিউটনের সূত্রটি ব্যাখ্যা কর।")
        self.assertIn("ত্বরণ", tokens)
        self.assertIn("একক", tokens)
        self.assertIn("সূত্র", tokens)

    def test_02_term_expansion(self):
        """Tests code-mixed English/Bangla academic synonym expansion."""
        exp = expand_query_terms("What is Newton's second law and acceleration?")
        self.assertTrue(any("নিউটনের" in term for term in exp))
        self.assertTrue(any("ত্বরণ" in term for term in exp))

        exp_db = expand_query_terms("ডাটাবেজ normalization কি?")
        self.assertTrue(any("স্বাভাবিকীকরণ" in term for term in exp_db))

    def test_03_bm25_index(self):
        """Tests indexing and lexical retrieval on synthetic documents."""
        passages = [
            {"id": "doc1", "title": "গতি ও বল", "text": "নিউটনের দ্বিতীয় সূত্রানুসারে বল ভরের এবং ত্বরণের গুণফলের সমান।", "kind": "textbook"},
            {"id": "doc2", "title": "রসায়ন", "text": "পানি একটি রাসায়নিক যৌগ যার সংকেত H2O।", "kind": "textbook"},
            {"id": "doc3", "title": "ইতিহাস", "text": "১৯৭১ সালের ১৭ এপ্রিল মুজিবনগর সরকার শপথ গ্রহণ করে।", "kind": "wikipedia"}
        ]
        index = BM25Index()
        index.build_from_passages(passages, verbose=False)
        self.assertEqual(index.doc_count, 3)

        results = index.search("ত্বরণ ও বলের সম্পর্ক", top_k=2)
        self.assertTrue(len(results) > 0)
        top_doc, score = results[0]
        self.assertEqual(top_doc["id"], "doc1")

    def test_04_prompt_builder(self):
        """Tests Stage 2 prompt formatting and Bengali digit conversion."""
        self.assertEqual(to_bn_digit(1), "১")
        self.assertEqual(to_bn_digit(25), "২৫")

        passages = [{"title": "পদার্থবিজ্ঞান", "text": "বস্তুর জড়তা..."}]
        prompt = build_rag_prompt("জড়তা কি?", passages)
        self.assertIn("### নির্দেশ:", prompt)
        self.assertIn("### ইনপুট:", prompt)
        self.assertIn("সূত্র [১] (পদার্থবিজ্ঞান)", prompt)
        self.assertIn("### উত্তর:", prompt)

    def test_05_citation_parsing_and_validation(self):
        """Tests Bengali citation extraction and verification."""
        resp = "নিউটনের প্রথম সূত্র জড়তার ধারণা দেয় [১] এবং দ্বিতীয় সূত্র বলের মান দেয় [২]।"
        parsed = parse_citations(resp)
        self.assertEqual(parsed, [1, 2])

        # Valid with 2 passages
        audit = validate_citations(resp, num_passages=2)
        self.assertTrue(audit["is_grounded"])
        self.assertEqual(audit["hallucinated_citations"], [])

        # Hallucinated citation [৩] with only 2 passages
        bad_resp = "সূর্য পূর্ব দিকে ওঠে [১] এবং পশ্চিমে অস্ত যায় [৩]।"
        bad_audit = validate_citations(bad_resp, num_passages=2)
        self.assertFalse(bad_audit["is_grounded"])
        self.assertIn(3, bad_audit["hallucinated_citations"])

    def test_06_abstention_detection(self):
        """Tests detection of proper model refusal/abstention."""
        ans1 = "প্রদত্ত তথ্যে এর উত্তর নেই। তথ্যে ৯৫তম জেলা সম্পর্কে কিছু বলা হয়নি।"
        self.assertTrue(evaluate_abstention(ans1))

        ans2 = "বাংলাদেশের রাজধানী ঢাকা।"
        self.assertFalse(evaluate_abstention(ans2))

    def test_07_retrieval_metrics(self):
        """Tests Recall@k and MRR computation."""
        retrieved = ["doc_A", "doc_B", "doc_C"]
        ground_truth = {"doc_B"}
        self.assertEqual(compute_recall_at_k(retrieved, ground_truth, k=1), 0.0)
        self.assertEqual(compute_recall_at_k(retrieved, ground_truth, k=2), 1.0)
        self.assertAlmostEqual(compute_mrr(retrieved, ground_truth), 0.5)

    def test_08_real_index_lookup(self):
        """Tests real multi-source index retrieval on textbook physics questions."""
        idx_path = os.path.join(ROOT_DIR, "Rag_llm", "indices", "bm25_default.json.gz")
        if not os.path.exists(idx_path):
            self.skipTest(f"Index {idx_path} not found.")

        index = BM25Index.load(idx_path)
        retriever = HybridRetriever(bm25_index=index)

        # Query 1: Formula for force
        results = retriever.retrieve("নিউটনের দ্বিতীয় সূত্র বল ও ত্বরণ", top_k=3)
        self.assertTrue(len(results) > 0)
        combined = " ".join([r.get("text", "") for r in results])
        self.assertTrue("ভর" in combined or "ত্বরণ" in combined or "বল" in combined)

if __name__ == "__main__":
    unittest.main()
