"""Bilingual English-Bangla academic terminology expansion for code-mixed queries."""

from typing import Dict, List, Set

# Curated academic dictionary mapping English/mixed terms to standard Bangla academic forms
ACADEMIC_TERM_DICT: Dict[str, List[str]] = {
    # Physics & Mechanics
    "newton's second law": ["নিউটনের গতির দ্বিতীয় সূত্র", "নিউটনের দ্বিতীয় সূত্র", "বল ও ত্বরণ"],
    "newton's 2nd law": ["নিউটনের গতির দ্বিতীয় সূত্র", "নিউটনের দ্বিতীয় সূত্র"],
    "newton's first law": ["নিউটনের গতির প্রথম সূত্র", "জড়তা"],
    "newton's third law": ["নিউটনের গতির তৃতীয় সূত্র", "ক্রিয়া ও প্রতিক্রিয়া"],
    "acceleration": ["ত্বরণ", "বেগের পরিবর্তনের হার"],
    "velocity": ["বেগ", "দ্রুতি"],
    "force": ["বল", "ভর ও ত্বরণের গুণফল"],
    "gravity": ["মহাকর্ষ", "অভিকর্ষ", "অভিকর্ষজ ত্বরণ"],
    "kinetic energy": ["গতিশক্তি"],
    "potential energy": ["বিভব শক্তি"],
    "work": ["কাজ", "বল ও সরণের গুণফল"],
    
    # Chemistry
    "periodic table": ["পর্যায় সারণি"],
    "covalent bond": ["সমযোজী বন্ধন"],
    "ionic bond": ["আয়নিক বন্ধন"],
    "acid": ["অম্ল", "এসিড"],
    "base": ["ক্ষার", "ক্ষারক"],
    "oxidation": ["জারণ"],
    "reduction": ["বিজারণ"],

    # Computer Science & Mathematics
    "normalization": ["ডাটাবেজ স্বাভাবিকীকরণ", "নর্মালাইজেশন", "নরম্যালাইজেশন"],
    "database": ["ডাটাবেজ", "তথ্যভাণ্ডার"],
    "time complexity": ["সময় জটিলতা", "টাইম কমপ্লেক্সিটি", "অ্যালগরিদম"],
    "binary search": ["বাইনারি সার্চ", "দ্বিমুখী অনুসন্ধান"],
    "sorting": ["বাছাইকরণ", "সর্টিং"],
    "derivative": ["অন্তরীকরণ", "অন্তরজ"],
    "integration": ["সমাকলন", "যোজিত ফল"],

    # History & National Affairs
    "liberation war": ["মুক্তিযুদ্ধ", "১৯৭১ সালের মুক্তিযুদ্ধ"],
    "mujibnagar government": ["মুজিবনগর সরকার", "১৭ এপ্রিল ১৯৭১"],
    "national poet": ["জাতীয় কবি", "কাজী নজরুল ইসলাম"],
    "language movement": ["ভাষা আন্দোলন", "১৯৫২ সালের ২১ ফেব্রুয়ারি"],
    "sectors": ["মুক্তিযুদ্ধের ১১টি সেক্টর", "সেক্টর কমান্ডার"]
}

def expand_query_terms(query: str) -> List[str]:
    """Checks for matching technical concepts in the query and returns expanded terms."""
    q_lower = query.lower()
    additions: Set[str] = set()
    
    for term, expansions in ACADEMIC_TERM_DICT.items():
        if term in q_lower:
            additions.update(expansions)
            
    return list(additions)
