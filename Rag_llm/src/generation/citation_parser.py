"""Parsing and validation of in-text citations ([১], [২], etc.) in generated responses."""

import re
from typing import List, Dict, Any, Set

BN_TO_EN_DIGITS = str.maketrans("০১২৩৪৫৬৭৮৯", "0123456789")
_CITATION_PATTERN = re.compile(r"\[([০-৯0-9]+)\]")

def parse_citations(response_text: str) -> List[int]:
    """Finds all citation indices in the response text and converts to 1-based integers."""
    raw_matches = _CITATION_PATTERN.findall(response_text)
    indices: List[int] = []
    
    for match in raw_matches:
        en_str = match.translate(BN_TO_EN_DIGITS)
        try:
            indices.append(int(en_str))
        except ValueError:
            continue
    return indices

def validate_citations(response_text: str, num_passages: int) -> Dict[str, Any]:
    """Validates citations against available passages."""
    indices = parse_citations(response_text)
    unique_indices = sorted(set(indices))
    
    valid = [idx for idx in unique_indices if 1 <= idx <= num_passages]
    hallucinated = [idx for idx in unique_indices if idx < 1 or idx > num_passages]
    
    return {
        "raw_citations_found": len(indices),
        "unique_citations": unique_indices,
        "valid_citations": valid,
        "hallucinated_citations": hallucinated,
        "is_grounded": len(valid) > 0 and len(hallucinated) == 0
    }
