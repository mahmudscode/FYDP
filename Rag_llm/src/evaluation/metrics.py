"""Evaluation metrics for RAG retrieval and generation."""

from typing import List, Dict, Any, Set

def compute_recall_at_k(retrieved_ids: List[str], ground_truth_ids: Set[str], k: int) -> float:
    """Computes Recall@k for retrieval."""
    if not ground_truth_ids:
        return 0.0
    top_k = set(retrieved_ids[:k])
    matched = top_k.intersection(ground_truth_ids)
    return len(matched) / len(ground_truth_ids)

def compute_mrr(retrieved_ids: List[str], ground_truth_ids: Set[str]) -> float:
    """Computes Mean Reciprocal Rank (MRR)."""
    for rank, doc_id in enumerate(retrieved_ids, 1):
        if doc_id in ground_truth_ids:
            return 1.0 / rank
    return 0.0

def evaluate_abstention(response_text: str) -> bool:
    """Checks whether the model properly abstained from answering."""
    abstention_markers = [
        "প্রদত্ত তথ্যে এর উত্তর নেই",
        "তথ্যে উল্লেখ নেই",
        "তথ্যে পাওয়া যায়নি",
        "কোনো তথ্য দেওয়া হয়নি"
    ]
    return any(marker in response_text for marker in abstention_markers)
