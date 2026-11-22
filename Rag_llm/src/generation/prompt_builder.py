"""Prompt construction for grounded generation with Stage 2 v2 model."""

from typing import List, Dict, Any

STAGE2_INSTRUCTION = (
    "নিচের তথ্যের ভিত্তিতে প্রশ্নের উত্তর দিন। শুধুমাত্র প্রদত্ত তথ্য থেকে উত্তর লিখুন। "
    "তথ্যে যা উল্লেখ নেই তা বানিয়ে লিখবেন না। উত্তরের সাথে প্রাসঙ্গিক সূত্রের নম্বর [১], [২] উল্লেখ করুন। "
    "যদি প্রদত্ত তথ্যে উত্তর না থাকে, স্পষ্টভাবে বলুন \"প্রদত্ত তথ্যে এর উত্তর নেই\"।"
)

# Bengali digit conversion for source tags
BN_DIGITS = str.maketrans("0123456789", "০১২৩৪৫৬৭৮৯")

def to_bn_digit(num: int) -> str:
    return str(num).translate(BN_DIGITS)

def build_rag_prompt(query: str, retrieved_passages: List[Dict[str, Any]]) -> str:
    """Formats retrieved passages and user query into the Stage 2 instruction template."""
    evidence_blocks = []
    
    for idx, passage in enumerate(retrieved_passages, 1):
        bn_num = to_bn_digit(idx)
        title = passage.get("title", "উৎস")
        text = passage.get("text", "").strip()
        evidence_blocks.append(f"সূত্র [{bn_num}] ({title}): {text}")
        
    evidence_text = "\n\n".join(evidence_blocks)
    input_text = f"{evidence_text}\n\nপ্রশ্ন: {query}"
    
    prompt = (
        f"### নির্দেশ:\n{STAGE2_INSTRUCTION}\n\n"
        f"### ইনপুট:\n{input_text}\n\n"
        f"### উত্তর:\n"
    )
    return prompt
