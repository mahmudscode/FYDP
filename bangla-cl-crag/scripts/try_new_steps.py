"""Live try of the evidence agent + search help + outline with the real writer:  python scripts/try_new_steps.py [short|long]"""
import json, os, sys, time
os.environ.update(CRAG_EVIDENCE="1", CRAG_SEARCH_HELP="1", CRAG_OUTLINE="1", CRAG_DENSE="0", CRAG_TEMPERATURE="0",
                  CRAG_RERANKER="/home/rashedul/project/FYDP/models/bge-reranker-v2-m3", CRAG_RERANKER_DEVICE="cpu", CRAG_KB_ACCEPT="ok,draft")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from crag import config                                    # loads the keys from .env
from crag.factory import build_lite
p = build_lite("data/kb_dev.jsonl")
print("steps on: evidence", p.c.evidence is not None, "| search_help", p.c.search_help is not None, "| outline", p.c.outline is not None, flush=True)
mode = sys.argv[1] if len(sys.argv) > 1 else "short"
qs = ["ডিএনএ-র পূর্ণরূপ কী?", "বাইনারি সার্চের সময় জটিলতা কত?", "রবীন্দ্রনাথ ঠাকুর কত সালে বিজ্ঞানে নোবেল পুরস্কার পান?", "র‍্যামের পূর্ণরূপ কী?"] if mode == "short" else ["ব্লকচেইন সম্পর্কে ৩০০ শব্দের প্রবন্ধ লিখুন"]
for q in qs:
    t = time.time(); r = p.answer(q, web=True)
    print(f"\nQ: {q}  [{time.time()-t:.0f}s]\nROUTE {r['route']} | flags {[f for f in r['flags'] if not f.startswith('section_skipped')]}")
    print("ANSWER:", r["answer"][:900])
    if r.get("evidence"): print("EVIDENCE:", json.dumps(r["evidence"], ensure_ascii=False)[:300])
    if r.get("sections"): print("SECTIONS:", [(s["heading"], len(s["text"].split())) for s in r["sections"]])
