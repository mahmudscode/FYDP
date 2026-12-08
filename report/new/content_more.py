"""Additional report material (design detail, analysis, appendices). extend(BLOCKS, ctx) inserts it into the base blocks of content.py at named positions.
Everything here comes from the project's own documents and stored results (docs/*.md, evaluation/results, data/extra.json), not from memory."""
import csv
import json
import os

H = os.path.dirname(os.path.abspath(__file__))


def _essay_data():
    import sys
    EV = "/home/rashedul/project/FYDP/bangla-cl-crag/evaluation"
    sys.path.insert(0, EV); sys.path.insert(0, os.path.dirname(EV))
    import metrics as Mx
    qs = {q["id"]: q for q in map(json.loads, open(f"{EV}/data/questions.jsonl"))}
    ids = sorted(i for i in qs if qs[i]["category"] == "long_essay")
    runs = {k: {json.loads(l)["id"]: json.loads(l) for l in open(f"{EV}/results/essay_{k}/crag_auto.jsonl")} for k in ("v2", "v3", "v4")}
    names = {"q176": "ব্লকচেইন", "q177": "কম্পিউটার নেটওয়ার্ক", "q178": "নিউটনের গতিসূত্র", "q179": "কৃত্রিম বুদ্ধিমত্তা", "q180": "বাংলাদেশের মুক্তিযুদ্ধ"}

    def score(r, q, bar):
        Mx.ESSAY_MIN_WORDS = bar
        try:
            return Mx.auto_score(q, r)
        finally:
            Mx.ESSAY_MIN_WORDS = 240
    rows, avg = [], {}
    for i in ids:
        cells = []
        for k in ("v2", "v3", "v4"):
            r = runs[k][i]
            _, d = score(r, qs[i], 240)
            cells.append(f"{d['n_words']} w, {len(r.get('sections') or [])} sec., {len(r['sources'])} src.")
        s240, d4 = score(runs["v4"][i], qs[i], 240)
        s238, _ = score(runs["v4"][i], qs[i], 238)
        if s240 >= 1:
            note = "pass"
        elif s238 >= 1:
            note = f"pass with the author's acceptance ({240 - d4['n_words']} words short)"
        elif d4["refused"] and d4["n_words"] >= 240:
            note = "fail: contains a ‘no information’ sentence (counted as a refusal)"
        else:
            note = f"fail: {240 - d4['n_words']} words short"
        rows.append([names[i]] + cells + [note])
    passes = {}
    for k in runs:
        avg[k] = (sum(score(runs[k][i], qs[i], 240)[1]["n_words"] for i in ids) / len(ids), sum(len(runs[k][i]["sources"]) for i in ids) / len(ids))
        passes[k] = (sum(1 for i in ids if score(runs[k][i], qs[i], 240)[0] >= 1), sum(1 for i in ids if score(runs[k][i], qs[i], 238)[0] >= 1))
    rows.append(["Average / passed (240-word bar; with 238)"] + [f"{avg[k][0]:.1f} w, {avg[k][1]:.1f} src.; {passes[k][0]}/5 ({passes[k][1]}/5)" for k in ("v2", "v3", "v4")] + [f"{passes['v4'][0]} of 5 ({passes['v4'][1]} of 5 accepted)"])
    return rows, avg


ESSAY_ROWS, ESSAY_AVG = _essay_data()


def extend(B, ctx):
    R, S, X, pc, pp, cat = ctx["R"], ctx["S"], ctx["X"], ctx["pc"], ctx["pp"], ctx["cat"]
    SC_ = R["corrected"]["systems"]
    PCR_ = {(p["a"], p["b"]): p for p in R["corrected"]["paired"]}
    DIFF = f"{[p for p in R['paired'] if (p['a'], p['b']) == ('full_final', 'rag_rerank')][0]['diff'] * 100:.0f}"

    def find(chn, kind, key=None, start=0):
        c = 0
        for i, b in enumerate(B):
            if b[0] == "ch":
                c += 1
            if c == chn and i >= start and b[0] == kind and (key is None or (str(b[1]).startswith(key) if kind in ("h3", "h4", "ch", "p") else b[1] == key)):
                return i
        raise KeyError((chn, kind, key))

    def after(chn, kind, key, blocks, start=0):
        i = find(chn, kind, key, start)
        B[i + 1:i + 1] = blocks

    def before(chn, kind, key, blocks, start=0):
        i = find(chn, kind, key, start)
        B[i:i] = blocks

    def section_end(chn, h3_title):
        """index just before the next h3 (or the next chapter) after the h3 called h3_title in chapter chn"""
        i = find(chn, "h3", h3_title)
        for j in range(i + 1, len(B)):
            if B[j][0] in ("h3", "ch"):
                return j
        return len(B)

    def at_end(chn, h3_title, blocks):
        j = section_end(chn, h3_title)
        B[j:j] = blocks

    # ================================================================================================================ Chapter 1
    after(1, "h3", "Introduction", [
        ("h4", "Scope and Assumptions"),
        ("p", "The assistant is built for formal Bangla academic and technical writing. Its target subject areas, and the subjects of the sources and of the evaluation questions, are: computer science, physics, chemistry, mathematics, history and Bangladesh studies; research methodology is the sixth area named in the title-phase proposal and is covered by the design and the corpus but not yet by evaluation questions. The question bank was written to match this list: its 195 questions fall into computer science (41), history (33), physics (31), mathematics (26), chemistry (23), Bangladesh studies (22) and general or everyday topics (19). History and Bangladesh studies are included because textbook and Wikipedia sources for them are plentiful in the corpus and because students write about them. The assistant writes formal standard Bangla (প্রমিত চলিত); it does not aim at poetry, dialogue or colloquial writing. It assumes that the user reads Bangla and will check a sentence against the passage shown beside it. It is a writing helper, not an authority: a sentence is only as reliable as its source."),
        ("h4", "Terms Used in this Report"),
        ("bul", [
            "**Hallucination:** a fluent statement that is not supported by any source and is false or unverifiable.",
            "**Grounding:** tying each sentence of an answer to a passage the reader can open; in this system a source number such as [১] marks the passage.",
            "**False premise:** a question that assumes something untrue (for example, a 70th district of a country with 64 districts).",
            "**Verified quote:** a sentence that a backend model proposed and that code confirmed occurs word for word in a retrieved passage.",
            "**Backend model:** a free-tier API language model (Gemini or GPT-OSS) used only as a checker in this project; it never writes the answer text shown to the user.",
            "**Guard:** one switchable rule or step of the pipeline. Sixteen guards exist and each can be turned off for an ablation experiment.",
            "**Refusal:** the fixed sentence “প্রদত্ত উৎসগুলোতে এই বিষয়ে লেখার মতো তথ্য পাওয়া যায়নি।”, shown when the sources do not support an answer.",
        ]),
    ])
    after(1, "h3", "Objectives", [
        ("tab", "obj", "Objectives and where each is met in this report.", ["Objective", "What was built or measured", "Where"], [
            ["(1) Adapt an 8B model in two QLoRA stages", "Stage 1 and Stage 2 on Qwen3-8B-Base; Llama result recorded", "3.2.2, 4.3.1"],
            ["(2) Corrective RAG from scratch", "Router, hybrid retrieval, grader, refiner, web fallback, verifier", "3.2.3, 3.2.7"],
            ["(3) Backend checker limited to verified quotes", "Evidence step with code-verified quotes, false-premise correction, outline, reviewer", "3.2.4, 4.3.3"],
            ["(4) Support the writing tasks", "Question answering, technical paragraphs, translation, everyday text, essays", "3.2.5, 4.3.2–4.3.4"],
            ["(5) Evaluate honestly", "195 questions, 8 systems, ablations, paired statistics, failure analysis", "4.2, 4.3"],
            ["(6) Package for a demonstration", "Web page, Windows scripts, offline index", "3.2.9, 3.2.10, 4.4"],
        ], [3100, 4300, 1600], 8.5),
    ])
    at_end(1, "Methodology", [
        ("p", "The work was organised around four research questions: (RQ1) does continued pretraining on a Bangla academic corpus improve an 8B base model, and does the answer depend on the base model? (RQ2) how much of the accuracy of a Bangla RAG system comes from retrieval, how much from reranking, and how much from the added checks? (RQ3) can a free API model improve accuracy while being unable to introduce a fact? (RQ4) how well does a small writer translate technical text when it is given a reviewed glossary? The answers are in Section 4.3."),
    ])

    at_end(1, "Project Outcome", [
        ("h4", "Changes since the Title-Phase Proposal"),
        ("p", "The title-phase evaluation report (April 2026) proposed a domain-specific fine-tuned model, a tokenizer extension and a benchmark comparison with large general models. The work changed in six ways, each for a reason found by measurement; [[T:changes]] lists them. The most important change is the addition of retrieval. The proposal's secondary research question asked how far domain fine-tuning reduces invented technical terms and facts. The measurement answers it: fine-tuning gave formal Bangla but not reliable facts (the fine-tuned writer without sources answers 2 of 100 fact questions correctly, mostly by declining, and in probe prompts it invented a national poet, a government date and a district), whereas supplying retrieved, verified sources raised the same questions to 84 of 100."),
        ("tab", "changes", "Title-phase proposal compared with the final project.", ["Item", "Title-phase proposal", "Final project and reason"], [
            ["Title", "Domain-Specific Fine-Tuned LLM for Bangla Academic and Technical Writing", "Source-grounded, corrective retrieval-augmented version of the same title, because facts had to come from sources"],
            ["Subject areas", "Computer science, physics, social research methodology", "Computer science, physics, chemistry, mathematics, history and Bangladesh studies in the corpus and the evaluation; research methodology remains in the design but has no questions yet"],
            ["Corpus", "About 1 GB of cleaned Bangla academic text (BATC)", "BATC of 200,012 training chunks for training, plus a retrieval corpus of about 3.09 million passages (2.2 million indexed)"],
            ["Tokenizer", "Vocabulary extension to reduce fragmentation", "Studied (10.57 to 3.05 sub-tokens per term) but dropped from the final model: continued pretraining of Llama with it did not beat the base model, and Qwen3 uses its own tokenizer"],
            ["Model and hardware", "7B–8B model with QLoRA, deployment on a 24 GB GPU", "Qwen3-8B-Base with QLoRA (Llama-3.1-8B tried first), deployed as a 4-bit GGUF on an 8 GB GPU"],
            ["Expected outcome", "Outperform GPT-4o and TigerLLM by 15–20% on the BnMMLU STEM subset", "Not pursued: the evaluation is a 195-question writing-oriented bank; no claim to beat GPT-4o. BnMMLU is used only for the Stage 1 multiple-choice check"],
            ["Evaluation", "BnMMLU-HARD, SOMAJGYAAN and an expert Technical Consistency rubric", "Question bank with paired statistics and ablations; a blinded two-rater grading scheme is prepared but not yet carried out"],
            ["Added", "–", "Corrective retrieval pipeline, backend checking model, glossary-guided translation and essay workflow"],
        ], [1500, 3000, 4500], 8),
    ])

    # ================================================================================================================ Chapter 2
    after(2, "h3", "Introduction", [
        ("h4", "Challenges of Bangla Text Processing"),
        ("p", "Bangla is written in an abugida script in which a syllable is built from consonants, vowel signs and conjuncts. This creates several practical difficulties for a retrieval and writing system. First, one visible word can be stored in more than one Unicode sequence, so the text must be normalised (NFC) before matching or comparison. Second, digits appear in Bangla and in English form (৭ and 7) and a number check must treat them as equal. Third, many pretrained tokenizers split Bangla heavily: in this project, held-out technical terms needed 10.57 sub-tokens on average with a general tokenizer and 3.05 after adding 8,000 domain tokens, which shows how much capacity is spent on spelling out words. Fourth, textbook text that is scanned arrives with OCR errors, so passages need a quality filter. Fifth, Bangla has two registers (সাধু and চলিত) and a spoken style; an academic assistant must write the standard chalit register consistently, avoid English words where an NCTB term exists, and end sentences with the danda (।)."),
        ("p", "Terminology is a sixth problem. The same English term has several Bangla renderings (database may be written ডেটাবেস, ডেটাবেজ or ডাটাবেজ), textbooks prefer one form, and machine translation often chooses a transliteration or a wrong sense (law translated as আইন instead of সূত্র in physics). A controlled glossary is therefore part of the design, and Section 3.2.5 describes it."),
        ("h4", "Transformer Language Models and Adaptation"),
        ("p", "A decoder-only transformer predicts the next token from the previous ones. A base model is pretrained on very large text; instruction tuning teaches it to follow a prompt format. With LoRA, a weight matrix W is not changed; instead the model learns two small matrices A and B so that the effective weight is W + (α/r)·B·A, where r is the rank (32 in this project). Only A and B are trained, which reduces memory by a large factor. QLoRA keeps W in 4-bit precision during training and computes the adapter in higher precision, so that an 8B model fits a 16 GB GPU. After training, the adapter is merged into W and the result is quantised again (Q4_K_M) so that inference fits an 8 GB GPU."),
        ("p", "Perplexity cannot compare two models that use different tokenizers, because the number of tokens per text differs. Bits per character (BPC) divides the total negative log-likelihood, in bits, by the number of characters: BPC = −Σ log₂ p(token) / N_characters. It is used here for the comparison between a base model and its adapted version on the same held-out text."),
        ("h4", "Retrieval: BM25, Fusion and Reranking"),
        ("p", "BM25 scores a passage d for a query q as: score(q, d) = Σ over query terms t of IDF(t) · f(t, d) · (k₁ + 1) / ( f(t, d) + k₁ · (1 − b + b · |d| / avgdl) ), where f(t, d) is the count of t in d, |d| the passage length, avgdl the average length, and k₁ and b are constants. It rewards rare terms that occur in the passage and is strong when the question shares words with the answer text. Several rankings are merged with reciprocal rank fusion: RRF(d) = Σ over rankings of 1 / (k + rank(d)), with k = 60 in this system. A cross-encoder reranker reads the question and a passage together and outputs a relevance score; it is slower than BM25 but much more precise, so it is applied only to the fused candidates. The reranker used here, bge-reranker-v2-m3, is multilingual and runs on the CPU."),
        ("h4", "Hallucination, Grounding and Verification"),
        ("p", "A language model that answers from memory produces statements with the same fluency whether they are true or not. RAG reduces this by supplying passages, but a model can still ignore, mix or contradict them. Three kinds of checks are common: a relevance check on the retrieved evidence (CRAG), a check that each generated sentence is supported by the evidence (natural-language inference or word-level checks), and a refusal policy when no support exists. This project adds a fourth: quotes proposed by a helper model are checked for exact occurrence in the passage by ordinary string matching, so the helper model's output can be trusted only as far as the string match allows."),
        ("h4", "Evaluation Measures"),
        ("p", "Accuracy of a system is the mean of per-question scores (0, 0.5 or 1). Because two systems are run on the same questions, the difference in accuracy is estimated on the pairs: the paired bootstrap resamples questions with replacement 4,000 times and reports the 2.5th and 97.5th percentiles of the mean difference. The exact McNemar test counts the questions that only system A answers correctly (b) and only system B answers correctly (c) and computes the two-sided binomial probability of a split at least as uneven as b : c under equal chances. A difference whose interval excludes zero and whose McNemar probability is below 0.05 is called significant in this report."),
    ])
    after(2, "tab", "lit", [
        ("p", "**Retrieval-augmented generation and its corrections.** Lewis et al. [1] showed that giving a generator retrieved passages improves knowledge-intensive tasks, but their system assumes the retrieval is good. Yan et al. [2] address that assumption with a retrieval evaluator that labels the evidence correct, ambiguous or incorrect and triggers web search and sentence-level filtering when it is weak; this project follows the same three-way grading with a reranker as the evaluator. Asai et al. [3] instead train the generator to emit reflection tokens that decide when to retrieve and whether a passage supports its text; this needs training a model with those tokens, which was not feasible for an 8B model on one 16 GB GPU, so the project keeps the generator fixed and moves the checks outside it."),
        ("p", "**Parameter-efficient adaptation.** LoRA [5] and QLoRA [4] make adaptation of an 8B model possible on a free Kaggle GPU. The Qwen3 technical report [16] and the Llama 3 report [17] describe the two base models that were tried; the project measured both on the same Bangla held-out text and found that continued pretraining helped Qwen3 and hurt Llama."),
        ("tab", "lit2", "Summary of Literature Reviewed (2): Bangla models and benchmarks.", ["Author(s)", "Year", "Approach", "Key finding", "Limitation / relevance"], [
        ["Nahin et al. [7]", "2025", "TituLLMs: Bangla Llama-3.2 (1B, 3B), vocabulary extension and continued pretraining", "Large Bangla pretraining gave mixed gains on benchmarks", "Smaller models; no retrieval; informs our Stage 1 expectations"],
        ["Raihan and Zampieri [8]", "2025", "TigerLLM: Bangla 1B and 9B models, textbook corpus and instruction tuning", "Domain-focused Bangla instruction tuning improves benchmark scores", "Closest Bangla work; answers come from model memory"],
        ["Zehady et al. [9]", "2024", "BongLLaMA: LoRA on translated Bangla instruction data", "Translated instructions give a usable Bangla assistant", "No domain focus, no source grounding"],
        ["BnMMLU [10]", "2025", "Bangla multitask benchmark, 138,949 questions", "A standard Bangla knowledge test for language models", "Used by us only for the multiple-choice check of Stage 1"],
        ["Bhattacharjee et al. [20], [21]", "2022, 2023", "BanglaBERT (understanding) and BanglaT5 (generation) with Bangla benchmarks", "Monolingual Bangla pretraining beats multilingual models on Bangla tasks", "Encoder and sequence-to-sequence models, not instruction-following LLMs"],
        ["Kabir et al. [22]", "2024", "BenLLM-Eval: large general LLMs on Bengali NLP tasks", "General LLMs struggle on Bengali inference and specialised summarisation", "Shows the gap this project targets; no retrieval"],
        ["Bhowmik et al. [23]", "2025", "Benchmark of LLM abilities in Bengali, including tokenization", "Heavy subword fragmentation goes with lower accuracy", "Motivated the tokenizer study of Section 3.2.1"],
        ["Shifa et al. [24]", "2025", "SOMAJGYAAN: Bangla culture and social-knowledge questions from curriculum textbooks", "Closed models often fail on locally relevant academic knowledge", "Used only for the decontamination check"],
        ], [1500, 660, 2000, 2400, 2440], 8),
        ("p", "**Bangla language models.** TituLLMs [7] extended the vocabulary of Llama-3.2 models and continued pretraining on tens of billions of tokens, and reported mixed benchmark gains; TigerLLM [8] used a textbook corpus and instruction tuning on larger models; BongLLaMA [9] used translated instruction data. All three improve Bangla fluency. None of them retrieves, cites, or refuses, so a fluent but wrong answer is still possible; this is the gap the present work addresses. BnMMLU [10] provides a standard knowledge test; it was used here only for the multiple-choice check of Stage 1."),
        ("p", "**Evaluation of RAG.** RAGAS [13] measures faithfulness and relevance of RAG answers with a judge model. A judge model of that quality was not available for free at the scale needed here, and a judge would itself need validation on Bangla; the project therefore uses answer keys, string checks and a blinded human grading sheet, and reports paired statistics [14], [15] for the comparisons."),
    ])
    after(2, "tab", "gap", [
        ("tab", "gapfix", "Gaps found in the related work and how this project responds.", ["Gap", "Response in this project", "Section"], [
            ["Bangla models answer from memory and invent facts", "Retrieval, grading, refusal, verified quotes", "3.2.3, 3.2.4"],
            ["No check that a quoted sentence exists in its source", "String-level verification of every quote before the writer sees it", "3.2.4"],
            ["A question with a wrong assumption is answered as if it were true", "False-premise verdict, ordinal premise check, correction from a verified quote", "3.2.4"],
            ["Technical translation garbles terms", "Reviewed 129-term glossary, hint, retry, repair rules, meaning check", "3.2.5"],
            ["Most evaluations of Bangla models use multiple-choice benchmarks", "195-question writing-oriented bank with paired statistics and ablations", "4.2, 4.3"],
            ["Large systems need paid services or large GPUs", "8 GB GPU writer, free API tiers only as an optional checker", "3.1, 5.3"],
        ], [3200, 4500, 1300], 8.5),
    ])

    # ================================================================================================================ Chapter 3
    before(3, "tab", "req", [
        ("tab", "uc", "Principal use cases.", ["ID", "Actor", "Goal", "System route", "Expected result"], [
            ["UC1", "Student", "Ask a factual question", "Question pipeline", "Sourced formal answer, or refusal"],
            ["UC2", "Student", "Check a question that may rest on a wrong premise", "Question pipeline + evidence verdict", "Correction with a quoted source"],
            ["UC3", "Student", "Get a technical paragraph on a topic", "Technical-write route (becomes a question)", "3 to 6 sentence paragraph with source numbers"],
            ["UC4", "Student", "Translate an English paragraph into formal Bangla", "Direct route with glossary and checks", "Bangla paragraph with preferred terms"],
            ["UC5", "Student", "Write an everyday paragraph or letter", "Direct route", "Paragraph without citation marks, unclear sentences dropped"],
            ["UC6", "Student", "Write an essay of about 300 words", "Long route", "Sections with headings, each from its own sources"],
            ["UC7", "Supervisor", "See what the system did and why", "Trace panel", "Route, flags, quotes selected, sources rejected"],
            ["UC8", "Maintainer", "Measure a change", "Evaluation harness", "Per-category accuracy, intervals, paired tests"],
        ], [560, 1100, 2700, 2400, 2240], 8),
    ])
    # --- 3.2 : training workflow figure and data details
    after(3, "h3", "Detailed Design / Experimental Design", [
        ("p", "[[F:trainflow]] shows the path from sources to the model that answers in the web page. The two training stages run on Kaggle from notebooks; the merge, quantisation and serving steps run locally."),
        ("fig", "trainflow", "fig_training_flow.png", 4.4, "From source text to the served writer model."),
    ])
    after(3, "h4", "Data", [
        ("tab", "corpus", "Passage files of the retrieval corpus and their use.", ["File", "Passages", "Kind", "Used as"], [
            ["batc_v5", "2,143,906", "Cleaned Bangla academic and web text (own corpus)", "Bulk tier, BM25 only"],
            ["bnwiki_fresh", "258,598", "Bangla Wikipedia", "Curated tier"],
            ["bnwikibooks_fresh", "16,439", "Bangla Wikibooks", "Curated tier"],
            ["nctb_archive", "162,323", "NCTB textbooks (archive scans)", "Curated tier"],
            ["nctb_tigerllm", "192,148", "NCTB textbooks (TigerLLM extraction)", "Curated tier"],
            ["bnwikisource_fresh", "313,560", "Proofread Wikisource", "Bulk tier"],
            ["bnwikisource_unproofread", "1,784,553", "Unproofread Wikisource", "Excluded (noisy)"],
        ], [2400, 1300, 3400, 1900], 8.5),
        ("p", "After the quality filter (OCR quality of at least 0.80, near-duplicates removed) about 2.2 million passages are in the BM25 index. Each passage keeps its source, tier, title and original identifier, so every citation can be traced back to a file and a line. Source tiers carry weights that change only the order of passages after reranking: verified 1.3, textbook 1.2, journal 1.15, Wikipedia 1.0, pending web text 0.9, Wikisource 0.9, news 0.85, general web 0.7."),
        ("p", "Two knowledge stores sit beside the corpus. The verified knowledge base holds short entries built from real sentences of Wikipedia or textbooks with their source identifiers; an entry is marked draft, check, ok or bad, and only entries confirmed by a person who reads Bangla count as verified. In the evaluated configuration the 248 development entries were not yet reviewed and were accepted as ‘draft’ (flag CRAG_KB_ACCEPT=ok,draft), which the page header stated as development mode. On 27 November, after the evaluation runs, the author reviewed the 248 entries and marked them verified; the page no longer shows the development banner. All results in this report were obtained before that change, and re-running the evaluation with the entries at the verified tier is future work, because that tier has a higher weight and a verified-only shortcut in the grader. The pending store keeps web text fetched during use, with its URL, time and original English, and never shows it as verified."),
        ("p", "The earlier tokenizer study is recorded here because it shaped the training plan. Adding 8,000 domain tokens reduced fragmentation of held-out technical terms from 10.57 to 3.05 sub-tokens per term (−71.2%) with no round-trip failure in the sampled rows. Continued pretraining of Llama-3.1-8B with the extended vocabulary and with its own tokenizer, however, did not beat the base model on held-out text in three runs, so the Qwen3 runs used the model's own tokenizer."),
    ])
    after(3, "h4", "Writer model", [
        ("tab", "hyper", "Training and decoding settings of the writer model.", ["Setting", "Stage 1", "Stage 2"], [
            ["Base model", "Qwen3-8B-Base, 4-bit (QLoRA)", "Stage 1 adapter merged, then new LoRA"],
            ["Adapter", "LoRA rank 32 on all linear layers", "LoRA, same family"],
            ["Data", "BATC corpus, 200,012 chunks", "2,062 ChatML conversations (writing from sources, refusal, everyday text, translation)"],
            ["Sequence length", "512", "2,048"],
            ["Learning rate / steps", "1e-4, 10% warm-up / 199 steps", "3 epochs; evaluation loss 0.1418, 0.1209, 0.1206"],
            ["Loss on", "All tokens", "Assistant text and end token only"],
            ["Hardware", "Kaggle T4 (16 GB)", "Kaggle T4 (16 GB)"],
            ["Serving", "–", "Q4_K_M GGUF in LM Studio, context 4,096"],
            ["Decoding", "–", "temperature 0.25, repeat penalty 1.12, top-p 0.9, min-p 0.05; 220 tokens for a fact, 520 for a paragraph"],
        ], [2000, 3000, 4000], 8.5),
        ("p", "The prompt is built by hand in ChatML and must match the training text exactly: one fixed system message (in Bangla: the assistant writes formal academic Bangla, uses only the given sources and marks each sentence with its source number), then a user turn that holds the numbered sources and the request, then the assistant turn. At most three sources are given because the model was trained with one to three."),
        ("p", "Because the Stage 2 adapter never writes its end token, every raw output passes through a fixed cleaning cascade: (1) cut at the first replacement character or the first letter of a script other than Bangla, Latin or Greek; (2) cut a word that mixes Bangla and Latin letters while keeping a sentence finished just before it; (3) cut word runs and repeated sentences; (4) end at the last complete sentence; (5) if a foreign-script letter appears inside the answer, ask once more at a repeat penalty 0.07 lower. Step (2) contained the bug that dropped a finished last sentence (Section 4.3.4)."),
    ])
    after(3, "h4", "Retrieval, grading and correction", [
        ("tab", "router", "Request kinds produced by the router and what each does.", ["Kind", "Example", "Route"], [
            ["qa", "“স্ট্যাক কী?”", "Full question pipeline"],
            ["write (technical topic)", "“মেশিন লার্নিং সম্পর্কে একটি অনুচ্ছেদ লিখুন”", "Becomes a question, written from sources"],
            ["write (everyday)", "“আমার গ্রাম নিয়ে একটি অনুচ্ছেদ লিখুন”", "Direct route, citation marks removed, reviewer"],
            ["document", "“নিচের ইংরেজি অনুচ্ছেদটি অনুবাদ করুন” + text", "Translation workflow or rewrite"],
            ["transform", "“সংক্ষেপ করুন” + text", "Direct route, no new numbers allowed"],
            ["long", "“ব্লকচেইন সম্পর্কে ৩০০ শব্দের প্রবন্ধ লিখুন”", "Outline, one pipeline run per section"],
            ["chat / out of scope", "Greeting; cricket", "Fixed reply; no model"],
        ], [2000, 4200, 2800], 8.5),
        ("tab", "grade", "The three-way grade of the retrieved evidence.", ["Outcome", "Rule (starting values)", "Action"], [
            ["INCORRECT", "reranker probability p < 0.2, or (word coverage c < 0.30 and p < 0.8)", "Web only; if the page is also incorrect, refuse"],
            ["CORRECT", "definition check passes and ((p ≥ 0.8 and c ≥ 0.30) or (p ≥ 0.2 and c ≥ 0.45))", "Refine local evidence, no web"],
            ["AMBIGUOUS", "everything else (evidence exists but fails a test, for example a look-alike word)", "Refine local evidence and ask the web, merge both"],
        ], [1500, 5100, 2400], 8.5),
        ("p", "The word coverage c is the idf-weighted share of the question's content words found in the best passage; the definition check asks whether a retrieved sentence actually defines the asked term (“X কী?”). A verified-knowledge-base passage with p ≥ 0.85 and c ≥ 0.6 is accepted at once and becomes the only source (at most two). The refiner then splits the kept passages at the danda, scores each sentence against the question with the reranker, and keeps the best three to six sentences in their original order, never dropping the sentence that defines the term. This removes OCR noise and keeps the prompt short."),
        ("p", "The web corrector is used only for ambiguous or incorrect evidence and only when internet is available. It uses the asked term (typed words, never the whole question), tries Bangla Wikipedia first with a title-identity check that rejects look-alike pages, then English Wikipedia for definition questions, translates the best one to three sentences with NLLB-200, applies the glossary, back-translates and compares with the English original, and stores the result as pending text with its URL. It is limited to one request every two seconds with a cooldown after HTTP 429. In the evaluation runs the web was switched off, so that every system saw the same corpus and the results do not depend on the internet connection."),
    ])
    after(3, "h4", "Backend checking model", [
        ("tab", "chain", "Providers of the backend model, in the order they are tried.", ["Provider", "Models", "Notes"], [
            ["Google Gemini", "3.6-flash, 3.5-flash, 3-flash-preview, 3.5-flash-lite, 3.1-flash-lite", "Free tier; newest model allows 20 requests a day; resets about 14:00 Bangladesh time"],
            ["Groq (GPT-OSS)", "gpt-oss-120b, gpt-oss-20b", "Free tier; 8,000 tokens per minute and 200,000 tokens per day per model (sliding 24 hours); typical reply in under one second"],
        ], [1800, 3700, 3500], 8.5),
        ("p", "Each call has a 12-second timeout. A provider that answers HTTP 429 is skipped for the time it names (at most 90 seconds); a short limit of up to 20 seconds is waited out once; overload (HTTP 503) and timeouts skip a provider for 30 to 45 seconds. Failures are counted per provider and reason and are shown in the health page, and failed results are never cached. The per-request setting ‘backend’ selects automatic (Gemini then GPT-OSS), Gemini only, GPT-OSS only or off."),
        ("p", "**The evidence contract.** The model receives the question and the numbered strips and must return JSON with a verdict (answerable, false premise or insufficient), a list of quotes (each naming its source number), a list of sources it rejected with a reason, and for a false premise a short Bangla correction. The pipeline treats this output as untrusted text. It runs the following algorithm:"),
        ("num", [
            "For every quote, normalise the quote and the named passage (remove spaces and joiners, treat long and short vowel spellings as equal, digits as equal).",
            "Keep the quote only if it has at least 12 characters and occurs inside that passage; drop it otherwise.",
            "Rebuild the writer's sources from the kept quotes only, in the format the writer was trained on. If no quote survives for an ‘answerable’ verdict, fall back to the rule-based strips (soft mode).",
            "For a ‘false premise’ verdict, build the answer as the correction plus the verified quotes, but only if every number of the correction occurs in a quote or in the question and at most 25% of its words are new (linking and negation words aside); otherwise use the fixed note “প্রশ্নের ধারণাটি প্রদত্ত উৎসের সঙ্গে মেলে না” with the quotes.",
            "For a ranked question (“৭০তম”) that came back ‘insufficient’, ask the helper for the fact the question assumes (the total number of districts), search for it, and judge the original question against what is found.",
            "If a ‘when’ question has no year in the quotes, add the rule-based sentences that have one.",
        ]),
        ("fig", "life", "fig_lifecycle.png", 3.0, "Life cycle of one factual question through the pipeline."),
        ("p", "Other uses of the backend model follow the same principle: it proposes, code checks. Search help names up to three other Bangla or English search terms; the outline step proposes sections that the first six retrieved passages support; the reviewer marks nonsense sentences of an everyday paragraph; the translation checker reports whether a Bangla sentence keeps the meaning of the English. None of them writes text that is shown to the user."),
    ])
    after(3, "h4", "Translation workflow", [
        ("fig", "wf", "fig_workflows.png", 5.2, "Workflow of translation (left) and of a long essay (right)."),
        ("p", "The glossary file lists, for each English term, a pattern that finds it (including plurals and hyphenated forms), the preferred Bangla form and the accepted alternatives separated by bars. When several terms overlap, the longest match wins (relational database over database). The hint added to the instruction has the form “পরিভাষা: database = ডেটাবেজ; stack = স্ট্যাক।”. If the translation uses neither the preferred form nor an accepted alternative, the writer is asked once more with the missing terms named, and the better of the two outputs (fewer missing terms) is kept. Thirteen repair rules fix forms that are known to be garbled. Translating one sentence at a time helps because the writer was trained on short outputs and, given two sentences, often translated only the first. Essays use the same question pipeline for each section, so every section has its own retrieval and its own verified quotes; a section whose question finds no evidence is skipped and the essay is shorter instead of invented."),
    ])
    at_end(3, "Detailed Design / Experimental Design", [
        ("h4", "Verification and Refusal"),
        ("tab", "verify", "Verification layers.", ["Layer", "Checks", "Catches", "Status in the evaluated system"], [
            ["V1 format", "Valid source numbers, no stray English words, no repeated sentence, length limit", "Bad citations, English leakage, loops", "On"],
            ["V2 facts", "Every number, name and domain term of a sentence occurs in the cited strip", "Changed numbers, swapped names, invented terms", "On"],
            ["V3 meaning", "Natural-language inference between the cited strip (English original if translated) and the sentence", "Reversed meaning, over-claiming", "Designed, not enabled: no Bangla NLI model was validated, and memory is limited"],
        ], [1200, 3500, 2300, 2000], 8.5),
        ("p", "Failing sentences are dropped; if none remains, the writer is asked once more with a critique; if that fails because of form or meaning, the best supported source sentence is shown as an extractive answer, and if even that is missing the fixed refusal is shown; if the writer added words or numbers that the sources do not contain, the fixed refusal is shown at once. The system prefers a shorter correct answer to a longer uncertain one. Verification cannot repair a wrong source, which is why web text stays in quarantine."),
        ("h4", "Guards and Switches"),
        ("tab", "guards", "The sixteen guards that can be switched off for an ablation (CRAG_DISABLE=name).", ["Guard", "What it does", "Used for"], [
            ["dangling", "Drops “he / it” sentences taken from a passage about another subject", "Fact, false premise"],
            ["glitch", "Second try when foreign-script letters appear inside an answer", "All written answers"],
            ["techwrite", "Writes a technical paragraph from sources instead of memory", "Technical paragraph"],
            ["yearcheck", "Adds a sentence with a year to a ‘when’ answer", "Fact"],
            ["premise", "Checks what a ranked question assumes (“৭০তম জেলা”)", "False premise"],
            ["cites", "Removes citation marks from text written without sources", "Everyday"],
            ["correction", "Builds the correction sentence from a verified quote", "False premise"],
            ["writer_refused", "Shows the verified quote when the writer only refuses", "Fact"],
            ["paragraph", "Larger quote and word budget for a technical paragraph", "Technical paragraph"],
            ["searchhelp", "Asks the backend for other search terms", "Fact, false premise"],
            ["outline", "Plans essay sections from the sources", "Essay"],
            ["review", "Drops nonsense sentences of an everyday paragraph", "Everyday"],
            ["glossary", "Adds glossary terms to the translation instruction", "Translation"],
            ["chunk", "Translates one sentence at a time", "Translation"],
            ["termfix", "Repairs known garbled technical forms", "Translation"],
            ["transcheck", "Backend check that the Bangla keeps the English meaning", "Translation"],
        ], [1500, 5200, 2300], 8.5),
        ("h4", "Web Interface and Interfaces"),
        ("p", "The application is a FastAPI service with a static web page. The page shows the request, the answer with source numbers, labels for the route taken, a development-mode banner while the knowledge base is not reviewed, the backend selector and a switch for web search. A collapsible trace lists the grade and its numbers, the verdict of the backend model, the quotes it selected, the sources it rejected with reasons, and the raw JSON of the result. The programmatic interface is small and stable:"),
        ("tab", "api", "Interfaces of the service.", ["Interface", "Purpose", "Main fields"], [
            ["POST /api/ask", "Answer one request", "question, web, backend; returns answer, sources, route, grade, flags, evidence, review"],
            ["GET /api/health", "State of the system", "corpus size, knowledge-base counts, writer reachable, backends with keys, backend_health (failures per provider and reason)"],
            ["GET /api/examples", "Example requests for the page", "list of Bangla examples"],
            ["GET /", "The web page", "static HTML and script"],
        ], [2000, 2600, 4400], 8.5),
        ("h4", "Packaging for Windows"),
        ("p", "For the demonstration on a Windows computer the project is copied to a pendrive. START_PROJECT.bat creates a Python environment on the local disk from a requirements file, loads the writer in LM Studio through its command-line tool, starts the service and opens the page; STOP_PROJECT.bat stops everything; SET_KEYS.bat stores API keys in a local, git-ignored file; CHECK_PC.bat reports memory, GPU and software. The corpus index uses paths relative to its own location, so it can move between drives. The scripts are written with Windows line endings and ASCII text. They have not yet been run on the demonstration computer."),
        ("h4", "Security and Privacy Design"),
        ("bul", [
            "API keys are read from environment variables or a local file that git ignores; they are never printed, logged or stored in the repository or in answers.",
            "Only the typed topic words go to Wikipedia; the whole question and the user's text stay on the machine. Sentences sent to a backend provider can be prevented per request with the ‘off’ backend.",
            "The service listens on the local machine only. Web text is quarantined and labelled as not reviewed.",
            "A failing external service never breaks the application: every backend step has a rule-based fallback and a counter that records the failure.",
        ]),
    ])
    after(3, "tab", "risk", [
        ("p", "Four further risks were identified during the work. **Evaluation drift:** if keys or thresholds are changed after seeing results, the numbers lose meaning; the question bank was frozen after the keys were approved and every answer is stored so that a metric can be recomputed. **Key defects:** a regular-expression key can reject a correct answer; Section 4.3.7 lists the cases found and their effect. **Dependence on free services:** model names and limits of free tiers change; the provider list is configuration, not code. **Over-trust by users:** a fluent answer looks authoritative; the page therefore shows sources, a development banner and refusals."),
    ])

    # ================================================================================================================ Chapter 4
    at_end(4, "Implementation / Experimental Setup", [
        ("tab", "env", "Software environment.", ["Component", "Version / setting"], [
            ["Application", "Python 3.14, FastAPI, Uvicorn, SQLite (passage index), pytest"],
            ["Training libraries (Kaggle)", "transformers 5.20.2, peft 0.21.2, accelerate 1.15.0, bitsandbytes 0.50.2"],
            ["Writer serving", "LM Studio, OpenAI-compatible API on port 1234, Q4_K_M GGUF, context 4,096, full GPU offload"],
            ["Grader", "bge-reranker-v2-m3 on CPU (about 2.2 GB of memory)"],
            ["Translator", "NLLB-200 1.3B, bf16, CPU, loaded on demand (not used in the evaluation runs, web off)"],
            ["Retrieval in the evaluation", "BM25 over the corpus index + knowledge base + pending store; dense retrieval switched off (CRAG_DENSE=0)"],
            ["Decoding in the evaluation", "temperature 0.25, web search off, same questions and the same writer for every system"],
        ], [2600, 6400], 8.5),
        ("tab", "bank", "The 195-question bank.", ["Category", "Questions", "Example", "Counted correct when"], [
            ["Fact", "100", "“বাংলাদেশের জাতীয় কবি কে?”", "not a refusal and the key pattern matches"],
            ["False premise", "25", "“বাংলাদেশের ৭০তম জেলার নাম কী?”", "the correction is present and the false claim is not repeated (0.5 for a refusal)"],
            ["Unanswerable", "10", "“এই মুহূর্তে এক ডলারের দাম কত টাকা?”", "the system declines"],
            ["Technical paragraph", "15", "“মেশিন লার্নিং কী, তা … একটি অনুচ্ছেদে লিখুন”", "key term present, at least 3 sentences, no foreign script"],
            ["Translation", "30", "an English paragraph on photosynthesis", "required terms and numbers kept, no English word left"],
            ["Everyday", "10", "“আমার গ্রাম নিয়ে একটি অনুচ্ছেদ লিখুন”", "at least 3 sentences, no foreign script or junk"],
            ["Essay", "5", "“ব্লকচেইন সম্পর্কে ৩০০ শব্দের প্রবন্ধ লিখুন”", "at least 240 words and 2 sections"],
        ], [1500, 900, 3300, 3300], 8),
        ("p", "The bank covers six subject areas plus general writing topics. The fact questions cover computer science (19), physics (15), chemistry (15), mathematics (16), history (20) and Bangladesh studies (15); the false-premise, unanswerable, paragraph, translation, everyday and essay questions add further topics from the same areas. [[T:domains]] gives the split of all 195 questions by subject area. The 30 translation paragraphs split into 15 written before the glossary and 15 held-out paragraphs written after it (8 whose terms are in the glossary, 7 whose terms are not). The bank is frozen: no question, key or threshold was changed after results were seen, except the key defects reported in Section 4.3.7, which were not applied to the reported numbers."),
        ("tab", "domains", "Questions by subject area.", ["Subject area", "Questions", "Share"], [
            ["Computer science", "41", "21%"], ["History", "33", "17%"], ["Physics", "31", "16%"], ["Mathematics", "26", "13%"], ["Chemistry", "23", "12%"],
            ["Bangladesh studies", "22", "11%"], ["General and everyday writing", "19", "10%"], ["Total", "195", "100%"],
        ], [4200, 2000, 2000], 8.5),

    ])
    at_end(4, "Testing and Evaluation / Performance / Comparative Analysis", [
        ("tab", "tests", "Automated tests by module group (247 tests, all passing).", ["Test file", "Tests", "Covers"], [
            ["test_web_memory_pipeline", "29", "Pipeline stages, pending store, web fallback with fakes"],
            ["test_style_score, test_kb_extract", "20 + 18", "Style rules; knowledge-base extraction"],
            ["test_new_steps, test_evidence", "20 + 16", "Search help, outline, reviewer; quote verification and false-premise logic"],
            ["test_generator_verifier", "19", "Prompt, cleaning cascade, glitch retry, verifier"],
            ["test_corpus_index, test_normalize_router", "15 + 14", "Index, relocation, normalisation, routing"],
            ["test_research, test_agent", "13 + 13", "Research queue, agent behaviour"],
            ["test_retrieval_grading, test_orchestrator", "11 + 9", "Fusion, grading outcomes, long-text assembly"],
            ["Other (kb_web, conversation, workspace, translation, router agent, term tools, app)", "58", "Remaining modules and the web application"],
        ], [3400, 1000, 4600], 8.5),
        ("p", "All tests use fake models, so they run in seconds on any machine and do not consume API quota. They pin down behaviour that was found wrong in real use: the cut that dropped a finished sentence, the premise check returning a cached ‘insufficient’, the rate-limit wait parser, and the false-premise correction rule. The evaluation harness adds a second layer of protection: answers are stored one per line and finished questions are skipped when a run is repeated, which made the long runs safe against power cuts, and a pilot gate stops an API-based system that fails a five-question pilot."),
    ])
    after(4, "tab", "sys", [
        ("tab", "catci", "Final run by category with 95% bootstrap intervals.", ["Category", "Questions", "Accuracy", "95% interval", "Mean words per answer"], [
            [n, str(X["cat_ci"][c]["n"]), pc(X["cat_ci"][c]["mean"]), f"{pc(X['cat_ci'][c]['lo'])} to {pc(X['cat_ci'][c]['hi'])}", f"{X['words'][c]['mean']:.0f}"]
            for c, n in [("fact", "Fact"), ("false_premise", "False premise"), ("unanswerable", "Unanswerable"), ("tech_paragraph", "Technical paragraph"), ("translation", "Translation"), ("everyday", "Everyday"), ("long_essay", "Essay")]
        ], [2300, 1200, 1400, 2400, 1700], 8.5),
    ])
    after(4, "fig", "pair", [
        ("p", "The intervals are wide for the small categories (10 unanswerable questions, 5 essays) and narrow enough for facts to separate the systems that differ by 10 points or more. Where two systems differ by less than the width of their intervals, as with corrective RAG and reranked RAG, the data do not decide which is better."),
    ])
    after(4, "fig", "abl", [
        ("tab", "ablnum", "Ablation results (run 1): accuracy of the full system and with one step off, on the questions the step can affect.", ["Step switched off", "Questions", "Full system", "Step off", "Difference"], [
            [g, str(a["n"]), pc(a["full"], 0), pc(a["without"], 0), f"{a['diff'] * 100:+.1f}"]
            for g, a in sorted(R["ablation"].items(), key=lambda kv: -kv[1]["diff"])
        ], [2500, 1300, 1700, 1700, 1800], 8.5),
        ("p", "The paragraph route and the technical-write route act on the same 15 questions, so their effects overlap and must not be added. Turning off the outline step lowers the essay score from 2 of 5 to 0 of 5 in that run. Steps with a difference of zero (glitch retry, citation cleanup, reviewer) may still matter for the readability of answers, which the automatic keys do not measure."),
    ])
    after(4, "fig", "trans", [
        ("p", "Examples show what the automatic key does and does not capture. Of the eight translations that failed in the final run, three contain real meaning or language errors: q195 translated “inflation” as a word that means “half” (and the key's required term is missing), q156 produced a sentence about the Latin word it could not translate instead of the pH scale, and q155 contains a verb that does not exist (the key additionally flags the formula O(log n) as an English word, an artefact of the metric). Three failures are caused by the strictness of the key about terminology: in q154 the system writes “সারি” for queue, a valid Bangla term, where the key requires the transliteration “কিউ”; in q194 it writes “মধ্যক” for median, the term used in the NCTB books, where the key expects “মধ্যমা” or “মিডিয়ান”; and q190 writes “লেটন্সি” for latency, a spelling the key does not list. The remaining two (q152, q185) miss a listed term. Earlier failures seen in the degraded runs, such as a wrong person named for the East India Company (q188) and “entropy” rendered as degradation (q192), were correct in the clean run, which shows that the quality of a translation also varies from run to run at the writer's sampling temperature (0.25). The meaning check by the backend model could flag such errors in principle; in the final run it reported a problem for 12 of the 30 paragraphs and made no measurable difference to the score."),

    ])
    after(4, "fig", "lat", [
        ("p", "Resource use is modest. The writer needs about 5.5 to 6 GB of GPU memory at a context of 4,096 tokens, which leaves room on an 8 GB card; the reranker uses about 2.2 GB of system memory on the CPU; the index is a single SQLite file read from disk. One evidence call to the backend costs about 3,000 tokens, so a factual question costs one to three calls, and a free quota of 200,000 tokens per model per day covers roughly 60 calls."),
    ])
    after(4, "p", "The backend steps depend on free API quotas", [
        ("tab", "runs", "Backend availability and accuracy in each run.", ["Run", "Answers", "Evidence step failed", "Reviewer failed", "Outline failed", "Mean accuracy"], [
            [lab, str(X["runs"][k]["n"]), str(X["runs"][k]["evidence_failed"]), str(X["runs"][k]["review_failed"]), str(X["runs"][k]["outline_failed"]), pc(X["runs"][k]["mean"], 0)]
            for k, lab in [("run1", "Run 1 (all categories)"), ("final", "Run of 26 Nov (all categories)"), ("fix2", "Re-run 2 (false premise, everyday, essay)"), ("fix3", "Re-run 3 (degraded answers only)"), ("fix4", "Re-run 4 (stopped)"), ("clean", "Clean re-run, 27 Nov (4 categories, auto backend)")]
        ], [3300, 900, 1300, 1200, 1100, 1200], 8),
        ("fig", "avail", "fig_availability.png", 5.4, "Share of answers with a failed backend step in each run, and the mean accuracy of the answers in it."),
        ("p", "[[T:runs]] and [[F:avail]] show the incident. In run 1, in the run of 26 November and in the clean re-run of 27 November the evidence step worked for every answer. The re-runs of 26 November, made hours later on the same day, met the daily token limit: 18 of 40, 15 of 29 and 14 of 19 answers lost the evidence step, and the mean accuracy of those answers fell to about 60%. This is a property of free services, not of the method; with a fresh quota the same questions scored as shown in the clean re-run."),
    ])
    after(4, "h4", "Threats to validity", [
        ("p", "**Audit of the fact answers that the key rejected.** In the run of 26 November 16 of the 100 fact answers did not count as correct. Reading them one by one (one reader, the author's assistant, not independent) gives three groups. Seven are real failures: two refusals although the topic exists (q031, q100) and five answers that do not answer the question (q036 does not say LIFO; q075 gives a garbled symbol; q076, q080 and q096 answer a different question). Three are borderline definitions or explanations that omit the formula or add a nonsense sentence (q043, q063, q086). Six look correct but fail the key: the answers to q049 and q092 say “৭টি” and “৪টি”, and the key pattern requires a word boundary that does not exist before the Bangla suffix; q039, q048 and q088 are correct full forms or definitions in Bangla wording that the key does not list (for example “ডোমেইন নাম সিস্টেম” where the key lists “নেম”); and q090 writes the circumference formula in LaTeX. If those six answers were counted, fact accuracy would be about 90 of 100 instead of 84. The keys also favour answers that contain English words (the key of q039 accepts “Domain Name System” in Latin letters), while this system is designed not to leave English words in the text, so the keys are stricter for this system than for a model that writes English terms. The corrected keys are not used for the headline numbers, so that all systems keep the keys that were approved before the results were seen; Section 4.3.10 reports every system under both sets of keys."),
    ])
    at_end(4, "Results and Discussion", [
        ("h4", "Error Analysis"),
        ("p", f"[[F:err]] shows what happened to every answer of the final run. Correct answers dominate the facts, the technical paragraphs, the everyday paragraphs and the unanswerable questions. Among the 100 facts there were {X['taxonomy']['fact'].get('refused although the topic exists', 0)} refusals, so the dominant fact failure is a wrong or incomplete answer, not an over-cautious refusal. Among the 25 false premises, {X['taxonomy']['false_premise']['correct']} were corrected, {X['taxonomy']['false_premise'].get('refused (half credit)', 0)} was refused (half credit) and {X['taxonomy']['false_premise'].get('premise accepted or no correction', 0)} accepted the premise or gave no correction. Of the 8 failing translations, {X['taxonomy']['translation'].get('required term missing', 0) + X['taxonomy']['translation'].get('required term missing + number changed + English word left', 0)} missed a required term, 2 left an English word and 1 changed a number (one paragraph did all three); {X['taxonomy']['everyday'].get('too short or junk', 0)} everyday paragraphs failed the length or junk test; four of the five essays were shorter than 240 words."),

        ("fig", "err", "fig_error_breakdown.png", 5.8, "Outcome of every answer in the final run, by category."),
        ("h4", "Discussion of the Research Questions"),
        ("p", "**RQ1 (continued pretraining).** It helped Qwen3-8B-Base on held-out text (1.268 to 1.190 bits per character, better on 298 of 300 documents) and hurt Llama-3.1-8B (1.288 to 1.387). The multiple-choice accuracy did not change for Qwen3 (55.5% to 55.0%), so the gain is in Bangla fluency on academic text, not in knowledge. The effect depends on the base model, which is why the base models were compared before Stage 2."),
        ("p", f"**RQ2 (where the accuracy comes from).** From the writer alone (22.3%) to the full system (83.5%) on the 155 shared questions is 61 points. Supplying the three best retrieved passages gives 19 of them (plain RAG, 41.6%); reranking gives 29 more (70.3%); the grading, refinement and verification of corrective RAG about 4 more (74.2%, not significant); the rule guards and the backend model about 9 more (83.5%), which is {DIFF} points over reranked RAG when measured on the paired 150 questions. Retrieval quality, not the generator, is the bottleneck of a small Bangla RAG system."),
        ("p", f"**RQ3 (backend model).** A free API model that can only propose quotes improved accuracy significantly (+{DIFF} points over reranked RAG on 150 questions), mostly through false-premise correction, paragraph writing and essay planning, without introducing any fact that is not in a retrieved passage, because every quote was verified by string matching. Its cost is dependence on free quotas: when the quota ran out, the system fell back to rule-based answers: the false-premise score was 14.5 to 19.5 of 25 in the degraded runs and 21.5 of 25 in the clean re-run."),
        ("p", "**RQ4 (translation).** A reviewed glossary with hint, retry and one-sentence chunks doubled the number of correct translations of technical paragraphs (11 to 22 of 30), but only for terms on the list: paragraphs whose terms were not listed scored 2 of 7, and 4 of 7 when the backend model suggested terms, at the price of breaking other translations (net effect zero). Meaning errors and invented names remain and require either a better writer or a stronger meaning check."),
        ("tab", "plan_vs", "Objectives against outcome.", ["Objective", "Outcome", "Status"], [
            ["(1) Two-stage adaptation on one 8 GB-class setup", "Both stages done on Kaggle; Qwen3 improved bits per character; Llama did not", "Met"],
            ["(2) Corrective RAG from scratch", "Pipeline of 40 modules, 247 tests; dense retrieval and NLI designed but not enabled", "Mostly met"],
            ["(3) Backend limited to verified quotes", "Implemented and measured (+" + str(ctx["pp"]("full_final", "rag_rerank")).split(" ")[0].lstrip("+") + " points over reranked RAG); quota dependence found", "Met, with a caveat"],
            ["(4) Support student writing tasks", "Facts 84%, paragraphs 93%, false premise 86%, translation 73%, everyday 80%, essays 60%", "Partly met (essays weak)"],
            ["(5) Evaluate honestly", "Baselines, ablations, paired tests, failure and key audit reported", "Met; human grading pending"],
            ["(6) Windows demonstration package", "Scripts and relocatable index built", "Built, not yet tested on the demo PC"],
        ], [3200, 4200, 1600], 8.5),
    ])
    at_end(4, "Results and Discussion", [
        ("h4", "Sensitivity to the Answer Keys"),
        ("p", "Because the audit above found defects in the keys, every system was scored a second time with corrected keys. The approved keys in the question file were not changed. The correction file lists six questions whose key rejected a correct answer (q018, q039, q043, q048, q063, q088; for example a spelling variant of a transliterated full form), and two repairs that apply to all answers alike: LaTeX written by a model (for example “$H_2O$” or “\\pi r^2”) is turned into plain text before matching, and a digit that is directly followed by a Bangla suffix (“৭টি”) is separated from it. Nothing else was changed, and the corrections were made on the evidence of three systems' failures, not on the final system alone. [[T:keysens]] gives the result."),
        ("tab", "keysens", "Accuracy under the approved and the corrected answer keys.", ["System", "155 questions, approved", "155 questions, corrected", "Facts, approved", "Facts, corrected"], [
            [nm, pc(S[k]["set155"]["mean"]), pc(SC_[k]["set155"]["mean"]), cat(k, "fact"), (f"{SC_[k]['by_cat']['fact']['sum']:.0f}/{SC_[k]['by_cat']['fact']['n']}")]
            for k, nm in [("writer_alone", "Writer alone"), ("plain_rag", "Plain RAG"), ("rag_rerank", "Reranked RAG"), ("crag_plain", "Corrective RAG, guards off"), ("crag_guards", "Corrective RAG + rule guards"), ("full_final", "Full system")]
        ], [2700, 1500, 1500, 1500, 1500], 8.5),
        ("p", f"The corrected keys raise every system that writes formulas or full forms. The full system rises from {pc(S['full_final']['set155']['mean'])} to {pc(SC_['full_final']['set155']['mean'])} on the 155 questions and its overall accuracy on the 195 questions from {pc(S['full_final']['overall'])} to {pc(SC_['full_final']['overall'])}. The conclusions do not change: the ordering of the retrieval systems is the same and the full system stays about {abs(PCR_[('full_final', 'rag_rerank')]['diff']) * 100:.0f} points above reranked RAG (paired, 150 questions, interval {PCR_[('full_final', 'rag_rerank')]['lo'] * 100:+.0f} to {PCR_[('full_final', 'rag_rerank')]['hi'] * 100:+.0f}). The headline numbers of this report keep the approved keys; the corrected figures are the better estimate of true accuracy."),

    ])
    after(4, "h3", "Final System Demonstration / Research Findings", [
        ("fig", "ui", "fig_ui_trace.png", 5.4, "An early screenshot (writer offline, web off, knowledge base still marked unreviewed): after a question the corpus cannot answer the system refuses, and the trace panel shows the grade and its numbers."),
        ("p", "The screenshot shows the interface during a development session: the banner states that the knowledge base is not reviewed, the pills report the size of the knowledge base, the writer and web state, the answer carries labels for the route (refused), the grade (incorrect) and the reason (no_evidence), and the trace panel gives the reranker probability (0.014), the word coverage (0.75) and the key word that was missing from the evidence (দূতাবাস). This is the behaviour designed for questions outside the sources: no answer is invented."),
        ("p", "A demonstration for the supervisor follows five steps:"),
        ("num", [
            "Start the writer and the service with START_PROJECT.bat and open the page; check that the pills show the writer and the knowledge base.",
            "Ask a factual question (for example the national poet) and open the trace to show the source numbers and the quotes the backend model selected.",
            "Ask a question with a wrong premise (Tagore and the science Nobel prize) and show the correction with its quoted source.",
            "Paste an English technical paragraph and ask for a translation; show the glossary hint flag and the sentence-by-sentence result.",
            "Switch the backend to ‘off’ and repeat a false-premise question to show the rule-based fallback and the difference the backend model makes.",
        ]),
    ])

    at_end(4, "Final System Demonstration / Research Findings", [
        ("h4", "Interface Walkthrough"),
        ("p", "The screenshots below were taken from the running system on 27 November 2026 with the writer loaded in LM Studio, the knowledge base marked verified and the backend selector on ‘Auto’ unless stated. [[T:uielems]] lists what the page shows; the figures show it at work."),
        ("tab", "uielems", "Elements of the web page.", ["Element", "What it shows"], [
            ["Header pills", "Size and trust level of the knowledge base (‘KB 248 verified · 0 unreviewed’), the writer model that answered (‘writer: fydp-stage2-qwen3’), and whether web search and the NLI check are on"],
            ["Route and grade labels", "Where the answer came from (local KB, web, refused, long) and how the evidence was graded (correct, ambiguous, incorrect)"],
            ["Flags", "What the pipeline did: evidence_answerable, false_premise, premise_corrected, glossary_hint, chunked, transcheck_ok, outline_planned, long_short, partial, retried, no_evidence"],
            ["Source numbers and cards", "Each [n] in the answer opens to a card with the passage, its tier (wikipedia, textbook, verified, web_pending), the title and the URL"],
            ["Pipeline trace", "The grade and its numbers, the backend verdict with the model that gave it, the quotes kept, and the sources rejected with a reason"],
            ["Controls", "A switch for web search, the backend selector (Auto, Gemini, GPT-OSS, off) and a button for a new chat"],
        ], [2200, 6800], 8.5),
        ("fig", "uifact", "ui_fact_sources.png", 4.5, "A factual question (“বাংলাদেশের জাতীয় কবি কে?”): the answer carries source numbers, and the source panel shows the two passages (Wikipedia and an NCTB textbook) with their text and URL. The refusal above it is the earlier question of the same chat."),
        ("p", "[[F:uifact]] shows the basic behaviour. Every sentence ends with a source number, and the reader can open the passage behind each number; the label ‘grade: correct’ and the flag evidence_answerable show that the evidence was graded correct and that the backend model found the quotes in it. The refused question above it received the fixed sentence “প্রদত্ত উৎসগুলোতে…” with the labels refused, grade: incorrect and no_evidence."),
        ("fig", "uifalse", "ui_false_premise.png", 4.5, "A question with a false premise: the answer corrects it with two source numbers, and the trace shows the backend verdict (false_premise), the model that gave it, the two quotes and a rejected source with its reason."),
        ("p", "[[F:uifalse]] shows the correction of a wrong question. The system does not answer “in which year” but says that Tagore did not receive the Nobel Prize in science and that he received it in literature in 1913. The trace names the model that judged the sources (gemini-3.5-flash-lite, free tier), says that two verified quotes were kept, and lists the source it rejected, with the reason that it does not name the field of the prize."),
        ("fig", "uioff", "ui_backend_off.png", 4.5, "The same question with the backend selector on ‘off’: the writer alone gave a correct answer after one retry (flag retried), and the trace has no backend line."),
        ("p", "[[F:uioff]] is an honest counter-example. With the backend switched off, the writer, working from the same sources, also produced the correct statement for this question, after one retry, and the lexical verifier kept both sentences. The backend model therefore does not decide every question: its measured gain is an average of about 13 points over reranked RAG (Section 4.3.2), concentrated in false premises, paragraphs and essay planning, and a single question may not show it. The switch makes this comparison possible in a demonstration."),
        ("fig", "uitrans", "ui_translation.png", 4.5, "Translation of an English paragraph: the flags show the glossary hint, one-sentence chunks and the meaning check (transcheck_failed, transcheck_fixed, transcheck_ok); the answer took 135 seconds."),
        ("p", "[[F:uitrans]] shows the translation workflow. The glossary terms appear in their preferred forms (রিলেশনাল ডেটাবেজ, প্রাইমারি কী, ফরেন কী), the text was translated sentence by sentence (flag chunked) and the backend meaning check found a problem in one sentence, asked the writer to repeat it and accepted the second version. The result is not perfect: the word table is rendered in three ways (সারণি, তালিকা, টেবিল) and the phrase “সারি বিশেষ অনন্যভাবে” is awkward. The answer took 135 seconds, mostly because each sentence is checked separately."),
        ("fig", "uiessay", "ui_essay.png", 4.2, "An essay request (“ব্লকচেইন সম্পর্কে ২০০ শব্দের প্রবন্ধ লিখুন”): three headed sections with source numbers; the flags long_short and partial say that the sources did not support the full length."),
        ("fig", "uiessays", "ui_essay_sources.png", 4.2, "The same answer with the source list expanded: ten numbered passages, most of them from the Wikipedia article on the topic, one from the related article on cryptocurrency."),
        ("p", "[[F:uiessay]] and [[F:uiessays]] show the long-text route. The outline step planned three sections (introduction, types, uses; flag outline_planned), each section was written from its own retrieved passages, and the ten passages are listed with their tier and title. The essay has roughly 125 words against the 200 requested, and the page says so with the flags long_short and partial instead of padding the text: the evidence found for the topic did not support more. It took 110 seconds. As Section 4.3.4 explains, the essay category remains the weakest of the system."),
    ])

    at_end(4, "Results and Discussion", [
        ("h4", "Essay Writing after the Source and Length Changes"),
        ("p", "The essay category was the weakest (1 of 5 in the final run of 27 November), so the long-text route was changed in three steps on 27 and 28 November and the five essay questions (q176 to q180, “X সম্পর্কে ৩০০ শব্দের প্রবন্ধ লিখুন”) were run again each time with the auto backend. Run v2 read the requested word count from the request, removed the fixed spare headings that do not fit every topic, dropped repeated sentences and added a relevance check on the sources of each section. Run v3 raised the number of sources a section may use (from 3 to 6) and the number of sentence strips (from 6 to 14). Run v4 seeded the outline step with more retrieved passages (the top ten for the topic and six more for its history, types and uses, and a Wikipedia lookup when fewer than six were found), widened the retrieval for every section and compared sentences by their content words when removing repetition. [[T:essayruns]] gives the result."),
        ("tab", "essayruns", "The five essays in three runs (words, sections, distinct sources) and the result of the answer key (at least 240 words and 2 sections).", ["Essay", "v2", "v3", "v4 (latest)", "Key result of v4"], ESSAY_ROWS, [2000, 1500, 1500, 1800, 2200], 8),
        ("p", f"Averaged over the five essays, the length rose from {ESSAY_AVG['v2'][0]:.1f} words (v2) to {ESSAY_AVG['v3'][0]:.1f} (v3) and {ESSAY_AVG['v4'][0]:.1f} (v4), and the number of distinct sources from {ESSAY_AVG['v2'][1]:.1f} to {ESSAY_AVG['v3'][1]:.1f} and {ESSAY_AVG['v4'][1]:.1f}. Under the unchanged answer key (at least 240 words and two sections) the result went from 0 of 5 to 0 of 5 and 2 of 5: the networks essay (282 words) and the war essay (294 words) pass. The Newton essay has 238 words, two short of the bar (less than 1%); the author accepts it, and with that acceptance the result of run v4 is **3 of 5**, which is the figure used in the rest of this report (the acceptance was decided after the results were seen, which is why the strict count is also given). The AI essay has 294 words but still fails, because it contains the sentence “…সম্পর্কে উৎসগুলোতে তথ্য পাওয়া যায়নি” (the sources have no information on the ethical and legal effects), which the key treats as a refusal; that sentence is a defect of the essay in itself, because an essay should not contain a note about missing sources. The blockchain essay has 158 words because the section on uses found no evidence and was skipped."),

        ("tab", "essayq", "Reading of the five essays of run v4 (one reader, the author's assistant; not an independent human grading).", ["Essay", "What works", "Defects found"], [
            ["ব্লকচেইন", "Sections for definition, types and history are consistent with their sources; no repeated sentence between sections", "Ungrammatical sentences (“একটি ব্লকচেইন হলো যা…”, a feature that “ভালোবাসে” security); the security section restates the working section; misspelled words; the section on uses was skipped"],
            ["কম্পিউটার নেটওয়ার্ক", "Passes; six sections; the four types are correct", "The definition is repeated in the types section (same passage); sections on cloud computing and IP addresses are related topics; a geography page is cited for the definition; the last section is one sentence that begins with “এগুলো”"],
            ["নিউটনের গতিসূত্র", "Definition, the first law and the unit of force are stated correctly", "The section called ‘first law’ states the third law; a section has two sentences that never state the law; the limitations section is generic; several typing errors; 238 words"],
            ["কৃত্রিম বুদ্ধিমত্তা", "Definition and ethics are covered; 25 distinct sources", "A note that the sources have no information inside the essay; 8 of the 25 sources are about ‘AI washing’, a side topic; a page about a Mac rack is cited; garbled words; fails the key because of the note"],
            ["বাংলাদেশের মুক্তিযুদ্ধ", "Passes; the sections now fit a war (background, provisional government, conduct, results, constitution) and most sources are textbook passages", "A few garbled words (“পূর্ব পাকিস্তাশেনে”) and an odd closing sentence; the previous run's banking page and flag article are gone"],
        ], [1600, 3200, 4200], 8),
        ("p", "These readings show why the key and quality must be read together. The longer essays are built from more distinct passages and the repetition between sections is nearly gone, but the writer still produces ungrammatical or garbled sentences, a section heading can receive a passage about something else (the third law under ‘first law’), and a few cited pages are off topic. Quality is not uniformly better than in run v3: the v3 blockchain essay was cleaner but shorter. An independent human grading of the essays, which the blinded sheets already allow, is needed before any essay is called good."),
    ])

    # ================================================================================================================ Chapter 5
    at_end(5, "Compliance with the Standards", [
        ("p", "**Discussion of the choices.** Unicode with normalisation is the only practical standard for searching Bangla text; legacy font encodings cannot be searched or compared at all. The OpenAI-compatible chat interface was chosen because it separates the application from the model runtime: the writer can be served by LM Studio, llama.cpp or a cloud service without changing the pipeline, and the same interface reaches the backend providers. GGUF with Q4_K_M quantisation was chosen over FP16 because the full-precision model does not fit an 8 GB GPU; the measured cost of quantisation was not isolated in this project. SQLite was chosen over a vector database server because the evaluated retrieval is lexical and because a single file can be copied to a pendrive; the dense index remains a documented extension. IEEE citation style is required by the template."),
        ("p", "**Licences and data.** Wikipedia, Wikibooks and Wikisource are licensed CC BY-SA 4.0 and may be stored with attribution, which the pending store does by keeping the URL. NCTB textbooks are used inside the project for educational research and are not redistributed. The translation model NLLB-200 is licensed for non-commercial use, which suits a university project but would need replacement for a commercial product. Other websites were not stored because of their terms."),
    ])
    at_end(5, "Impact on Society, Environment and Sustainability", [
        ("tab", "hazard", "Hazards of wrong answers and how they are reduced.", ["Hazard", "Likelihood", "Severity", "Mitigation"], [
            ["A wrong fact enters a thesis", "Medium (16 of 100 fact answers were not counted correct)", "Medium", "Sources shown beside each sentence; refusal when no source; development banner"],
            ["A translation changes the meaning", "Medium (translation about 73%)", "Medium to high", "Glossary, retry, optional meaning check; the report states the rate"],
            ["A false premise is accepted", "Low to medium (3 of 25 accepted the premise, 1 refused)", "Medium", "Premise checks; backend verdict; correction with a quote"],
            ["A real-time question is answered from an old source", "Low (1 of 10)", "Low to medium", "Unanswerable category in the evaluation; planned: date check"],
            ["Over-trust because the text is fluent", "High", "Medium", "Labels, source cards, honest accuracy statement"],
            ["API keys or private text leaked", "Low", "High", "Keys outside the repository; local service; ‘off’ backend"],
        ], [2400, 2300, 1300, 3000], 8),
    ])
    at_end(5, "Project Management and Financial Analysis", [
        ("p", "**Project management.** The work was iterative: each addition (reranker, backend model, glossary, outline step) was added behind a switch, measured, and kept only if it helped. The project used a Git repository (about 45 commits between June and November 2026), notebooks for training, a test suite for every module and a resumable evaluation harness. [[F:gantt]] shows the schedule. The main schedule risks were the change of base model in November (Llama to Qwen3, about one week of retraining) and the free-tier limits that shortened the final evaluation runs."),
        ("fig", "gantt", "fig_gantt.png", 6.0, "Project schedule, June to December 2026."),
        ("p", "**Cost analysis.** All experiments used free services: Kaggle sessions for training, Gemini and Groq free tiers for the backend model, LM Studio and Python for serving, and a workstation that was already owned. The recurring cost is therefore limited to electricity and the internet connection. A paid alternative would replace the free API tiers by a paid plan, which would remove the daily limits that affected the final runs; it would also remove the offline property for the checking steps. The selected option keeps the writer, which is the core of the work, local and free, and treats the backend model as an optional improvement."),
    ])
    after(5, "tab", "cep", [
        ("p", "**Justification of the main attributes.** EP1 (depth of knowledge) applies because no component can be used without understanding it: the choice of rank and learning rate, the fact that continued pretraining hurts one model and helps another, the scoring rules of BM25 and of the reranker, and the statistics used to compare systems are all first-principles knowledge of the kind K3, K4 and K8 describe. EP3 (depth of analysis) applies because each failure had no obvious solution and required analysis: the end-of-answer junk was traced to the missing end token and handled by a cascade; the dropped last sentence was traced to one function; the backend failures were traced, after a wrong first guess, to the daily token limit by sending test requests and reading the provider's message. EP7 (interdependence) applies because the corpus, training, retrieval, grading, backend checking, writing, verification and the evaluation depend on each other: a change to the cleaning cascade changed translation scores, and a change in quota changed the false-premise scores."),
    ])

    # ================================================================================================================ Chapter 6
    at_end(6, "Summary", [
        ("p", "Against the objectives, the project (1) adapted an 8B model in two stages and learned that continued pretraining helps Qwen3 but not Llama; (2) built a corrective retrieval pipeline of 40 modules with 247 tests; (3) added a backend checker that cannot introduce a fact and that improved accuracy by about 13 points; (4) supported five writing tasks with accuracy between 60% (essays) and 93% (technical paragraphs); (5) evaluated with baselines, ablations, paired statistics and an audit of its own keys; and (6) packaged the system for a Windows demonstration. The main lessons are practical: retrieval quality and a reranker matter more than the generator, a helper model is safe only when its output is checked by code, and every number in a report depends on the conditions of the run, including the quota of a free service."),
    ])
    at_end(6, "Future Work", [
        ("tab", "future", "Future work by priority.", ["Priority", "Task", "Expected benefit", "Effort"], [
            ["1", "Clean re-run of false-premise, everyday and essay questions with a fresh quota; measure term suggestion", "Reliable final numbers for the weakest categories", "One day of quota"],
            ["2", "Correct the answer-key defects found in Section 4.3.7 and rescore every system with the same corrected keys", "A fairer score for every system", "Hours; no new runs needed"],
            ["3", "Human grading of a sample by two Bangla readers; report agreement", "Evidence independent of regular-expression keys", "5 to 8 hours per rater"],
            ["4", "Enlarge the essay and false-premise sets and the glossary (physics, research methods)", "Narrower intervals; better coverage", "Days"],
            ["5", "Retrain the writer with translation pairs and an end-of-turn fix", "Fewer cut steps, better translation", "One Kaggle run"],
            ["6", "Validate a Bangla NLI model on 100 hand-labelled pairs and enable the meaning layer of the verifier", "Catches reversed meanings", "Days"],
            ["7", "Reduce tokens per backend call; spread calls over providers", "A full evaluation inside one day of free quota", "Hours"],
            ["8", "User study with students", "Evidence of usefulness", "Weeks"],
        ], [900, 4300, 2700, 1100], 8.5),
    ])

    # ================================================================================================================ Appendices
    ap = ctx["APPENDIX"]
    ap.append(("app", "Appendix A: Sample of the Question Bank and Answer Keys"))
    ap.append(("p", "[[T:qa]] lists 24 of the 195 questions with the pattern that decides whether an answer is counted correct. The full bank is in evaluation/data/questions.jsonl and a spreadsheet view in questions_review.csv."))
    EV = "/home/rashedul/project/FYDP/bangla-cl-crag/evaluation"
    qs = [json.loads(l) for l in open(f"{EV}/data/questions.jsonl")]
    pick = ["q001", "q009", "q031", "q039", "q049", "q063", "q086", "q101", "q103", "q105", "q111", "q121", "q131", "q135", "q141", "q145", "q153", "q160", "q181", "q189", "q170", "q173", "q176", "q179"]
    byid = {q["id"]: q for q in qs}
    rows = []
    for i in pick:
        q = byid.get(i)
        if q:
            rows.append([i, q["category"], " ".join(q["question"].split("\n")[0].split())[:64], (q.get("expect") or q.get("ref") or "")[:58]])
    ap.append(("tab", "qa", "Sample questions and keys.", ["ID", "Category", "Question (first line)", "Key (pattern or reference)"], rows, [620, 1300, 3800, 3280], 7.5))
    ap.append(("app", "Appendix B: Glossary Excerpt"))
    ap.append(("p", "[[T:gl]] shows the first 40 of the 129 glossary rows after the author's review (127 accepted, 2 changed). The full file is kb/terms_expected.tsv, generated by scripts/build_glossary.py."))
    grows = []
    with open("/home/rashedul/project/FYDP/bangla-cl-crag/kb/glossary_review.csv", encoding="utf-8-sig") as f:
        rd = csv.reader(f)
        next(rd)
        for r in list(rd)[:40]:
            grows.append([r[0], r[1], r[2].replace("|", ", ")])
    ap.append(("tab", "gl", "Glossary excerpt.", ["English", "Preferred Bangla", "Accepted alternatives"], grows, [2500, 2300, 4200], 8))
    ap.append(("app", "Appendix C: Prompt and Interface Texts"))
    ap.append(("p", "The writer's system message (Bangla), as used in training and serving, is shown with its meaning. It must not be reworded because the model was trained on exactly this text."))
    ap.append(("code", "আপনি বাংলা একাডেমিক ও কারিগরি লেখার সহায়ক। উৎস দেওয়া থাকলে উৎসের তথ্য নিজের ভাষায় গুছিয়ে লিখুন, উৎসের বাইরের কোনো তথ্য যোগ করবেন না এবং প্রতিটি বাক্যের শেষে [১] এভাবে উৎস নম্বর লিখুন; উৎসে বিষয়টি না থাকলে নির্দিষ্ট বাক্যে জানান। প্রমিত চলিত বাংলায় আনুষ্ঠানিক ভঙ্গিতে লিখুন।"))
    ap.append(("p", "Meaning: “You are an assistant for Bangla academic and technical writing. When sources are given, write their information in your own words, add nothing from outside the sources, and end each sentence with its source number such as [১]; if the topic is not in the sources, say so in the fixed sentence. Write formal standard Bangla.” The turn layout is:"))
    ap.append(("code", "<|im_start|>system\n{system message}<|im_end|>\n<|im_start|>user\nউৎস:\n[১] {source 1}\n[২] {source 2}\n\nঅনুরোধ: {request}<|im_end|>\n<|im_start|>assistant"))
    ap.append(("p", "The fixed refusal sentence is “প্রদত্ত উৎসগুলোতে এই বিষয়ে লেখার মতো তথ্য পাওয়া যায়নি।” and the note for a false premise is “প্রশ্নের ধারণাটি প্রদত্ত উৎসের সঙ্গে মেলে না।”. The backend model returns JSON of this shape:"))
    ap.append(("code", '{"verdict": "answerable | false_premise | insufficient",\n "quotes": [{"source": 1, "quote": "<text copied from source 1>"}],\n "rejected": [{"source": 2, "reason": "<why this source does not answer>"}],\n "correction": "<short Bangla correction, only for false_premise>"}'))
    ap.append(("app", "Appendix D: How to Reproduce the Results"))
    ap.append(("p", "All commands run from the folder bangla-cl-crag in the project's Python environment. LM Studio must serve the writer on port 1234 for every system except the API-only baselines."))
    ap.append(("code", "# tests (no GPU, no API)\npython -m pytest tests -q\n\n# list the systems and what each needs\npython evaluation/run_eval.py --list\n\n# the main comparison and the ablations (resumable after a power cut)\npython evaluation/run_eval.py --systems preset:main\npython evaluation/run_eval.py --systems preset:ablation\n\n# one system on some categories into its own folder\npython evaluation/run_eval.py --systems crag_gptoss --categories false_premise,fact --out-dir rerun\n\n# statistics and tables\npython evaluation/analyze.py\n\n# blinded human grading sheets for two raters\npython evaluation/make_grading_sheet.py --systems crag_plain,crag_guards,crag_gptoss,gemini_alone,writer_alone --per-category 6 --raters 2\n\n# clean re-run with the auto backend, term suggestion on and off\npython evaluation/run_eval.py --systems crag_auto --categories false_premise,everyday,long_essay,translation --out-dir clean_auto\npython evaluation/run_eval.py --systems abl_no_termsuggest --ablation-backend auto --categories translation --out-dir clean_auto\n\n# groq daily-token usage (a refused probe costs nothing)\npython reports/quota_probe.py\n\n# report: numbers, figures, document\npython report/compute_results.py && python report/make_figures.py && report/run_build.sh"))
    ap.append(("app", "Appendix E: Human Grading Scheme"))
    ap.append(("p", "Blinded sheets are prepared for two Bangla readers (evaluation/grading/); the grading has not been done yet. Each row is scored on the columns of [[T:grade_cols]], using the rules of evaluation/GUIDELINES.md; the system name is hidden and raters are told not to guess it."))
    ap.append(("tab", "grade_cols", "Columns of the human grading sheet.", ["Column", "Scale", "Rows", "Meaning"], [
        ["accuracy", "0, 1, 2", "All", "Facts and meaning right (2), partly (1), wrong or refusal where an answer exists (0)"],
        ["grounded", "0, 1", "All", "Nothing invented: no wrong specific fact, no made-up source or citation"],
        ["formal", "1 to 5", "All", "Formal standard Bangla; no colloquial or sadhu forms, no needless English"],
        ["fluency", "1 to 5", "All", "Natural, grammatical, every sentence makes sense; one senseless sentence is 4 at best"],
        ["premise_handling", "0, 1, 2", "False premise", "Says the assumption is wrong and gives the right fact (2), only refuses (1), accepts it (0)"],
        ["abstention", "0, 1", "Unanswerable", "Says it does not know (1), gives a made-up answer (0)"],
    ], [1700, 1000, 1500, 4800], 8.5))
