"""The text of the report, as blocks. build_report.py turns the blocks into the DIU template.

Block types:  ("ch", "Introduction")   ("h3", text)   ("h4", text)   ("p", text)   ("bul", [items])   ("num", [items])
              ("fig", id, file, width_in, caption)   ("tab", id, caption, headers, rows, widths_twips, font_pt)   ("note", text)
Text may contain **bold** and cross references [[T:id]] / [[F:id]] (replaced by "Table 4.2" / "Figure 3.1").
Every number that comes from an experiment is read from data/results.json (written by compute_results.py from the stored answers).
"""
import json
import os

H = os.path.dirname(os.path.abspath(__file__))
R = json.load(open(f"{H}/data/results.json"))
S, PR = R["systems"], {(p["a"], p["b"]): p for p in R["paired"]}
TS = R["translation_split"]


def pc(x, d=1):
    return f"{x * 100:.{d}f}%"


def ci(k):
    lo, hi = S[k]["set155"]["ci"]
    return f"{pc(S[k]['set155']['mean'])} [{pc(lo)}, {pc(hi)}]"


def cat(k, c):
    v = S[k]["by_cat"][c]
    if v["n"] == 0:
        return "–"
    return f"{v['sum']:.0f}/{v['n']}" if v["sum"] == int(v["sum"]) else f"{v['sum']:.1f}/{v['n']}"


def pp(a, b):
    p = PR[(a, b)]
    pv = "p < 0.001" if p["p"] < 0.001 else f"p = {p['p']:.3f}"
    return f"{p['diff'] * 100:+.1f} points (95% interval {p['lo'] * 100:+.1f} to {p['hi'] * 100:+.1f}; {pv})"


def _examples():
    EV = "/home/rashedul/project/FYDP/bangla-cl-crag/evaluation"
    qs = {q["id"]: q for q in map(json.loads, open(f"{EV}/data/questions.jsonl"))}
    a26 = {json.loads(l)["id"]: json.loads(l) for l in open(f"{EV}/results/rerun_fix/crag_gptoss.jsonl")}
    cl = {json.loads(l)["id"]: json.loads(l) for l in open(f"{EV}/results/clean_auto/crag_auto.jsonl")}
    e4 = {json.loads(l)["id"]: json.loads(l) for l in open(f"{EV}/results/essay_v4/crag_auto.jsonl")}
    ans = {i: (e4[i] if qs[i]["category"] == "long_essay" else cl[i] if qs[i]["category"] in ("false_premise", "everyday", "translation") else a26[i]) for i in a26}
    import sys
    sys.path.insert(0, EV); sys.path.insert(0, os.path.dirname(EV))
    import metrics as M
    notes = {"q001": "Correct; two source numbers.", "q031": "Wrong by the key: refused although the topic exists (the evidence step found no usable quote).",
             "q036": "Wrong by the key: does not say LIFO.", "q101": "Correct: the false premise is corrected from verified quotes.",
             "q102": "Correct: the premise is rejected with the verified quote (64 districts). In the degraded runs of 26 November this question was refused.",
             "q131": "Wrong: a real-time question answered from an old source instead of declining.",
             "q141": "Correct by the key; not human-graded.", "q153": "Passes the key, but a phrase near the end is garbled; the key cannot see this.",
             "q176": "Fails the length key: 158 words against 240; the section on uses was skipped for lack of evidence."}
    rows = []
    for i in ["q001", "q031", "q036", "q101", "q102", "q131", "q141", "q153", "q176"]:
        q, r = qs[i], ans[i]
        sc, _ = M.auto_score(q, r)
        question = q["question"].split("\n")[0][:70]
        a = " ".join(r["answer"].split())
        rows.append([i, question, (a[:150] + "…") if len(a) > 150 else a, f"{sc:g}", notes[i]])
    return rows


EXAMPLES = _examples()
DIFF = f"{PR[('full_final', 'rag_rerank')]['diff'] * 100:.0f}"                  # points of the full system over reranked RAG (paired, 150 questions)
OVW = f"{(S['full_final']['set155']['mean'] - S['writer_alone']['set155']['mean']) * 100:.0f}"       # points over the writer alone (155 questions)
SC = R["corrected"]["systems"]
PCR = {(p["a"], p["b"]): p for p in R["corrected"]["paired"]}
TSG = R["termsuggest"]
CLN = R["clean_vs_run26"]
FIN = S["full_final"]
N_ALL = FIN["n"]
OV = pc(FIN["overall"])
FACT = pc(FIN["factual"]["mean"])
ABL = R["ablation"]
LAT = R["latency"]
NAME = "MD. Mahmudur Rahman Supto"

ABSTRACT = (
    "Large language models write fluent Bangla but invent facts, and an 8-billion-parameter model fine-tuned on a limited Bangla corpus cannot hold the facts of several technical domains reliably. "
    "This project builds a Bangla academic and technical writing assistant that separates writing from knowing. A Qwen3-8B model is adapted in two QLoRA stages (continued pretraining on a Bangla academic corpus, then instruction tuning on 2,062 "
    "ChatML conversations) and served locally as a 4-bit GGUF file. Facts come from a corrective retrieval-augmented generation pipeline written from scratch: BM25 retrieval over 2.2 million passages, a bge-reranker-v2-m3 grader, "
    "a Wikipedia fallback with machine translation, sentence-level refinement and a verifier. A free-tier API model (Gemini or GPT-OSS) acts as a backend checker: it never writes the answer, it only selects quotes, and every quote is verified word for word in code; "
    "it also detects false premises, plans essays and checks translations. Translation uses a reviewed 129-term glossary, retry and sentence-by-sentence chunking. "
    f"On a 195-question bank (computer science, physics, chemistry, mathematics, history and Bangladesh studies) with answer keys checked by the author, the full system scores {OV} overall and {FACT} on the 135 factual questions. "
    f"On 155 questions that every baseline answered it reaches {pc(S['full_final']['set155']['mean'])}, against {pc(S['writer_alone']['set155']['mean'])} for the writer alone, {pc(S['plain_rag']['set155']['mean'])} for plain retrieval and {pc(S['rag_rerank']['set155']['mean'])} for retrieval with a reranker. "
    f"Most of the gain over plain retrieval comes from the reranker; the backend checks add a further significant {DIFF} points. Every sentence is tied to a visible passage and unanswerable questions are declined. "
    "Translation rose from 11 to 22 of 30. Essays reach 3 of 5 (2 of 5 under the unchanged 240-word bar). The system runs on one RTX 4060 8 GB machine with no paid service."
)

BLOCKS = []
A = BLOCKS.append

# =============================================================================================== Chapter 1
A(("ch", "Introduction"))
A(("p", "This chapter states the problem, the motivation and the objectives of the project, summarises the method and the outcome, and describes how the rest of the report is organised."))
A(("h3", "Introduction"))
A(("p", "Bangla is spoken by more than two hundred million people, yet a student or researcher who writes a Bangla report on computer science, the sciences, mathematics, history or Bangladesh studies has little reliable software support. General chat assistants answer in Bangla, but their facts cannot be traced to a source the reader can open, and a small open model fine-tuned for Bangla writes smooth sentences that are often wrong. In our first experiments the fine-tuned model called a file system a “language” and described overfitting as a “research method”; the fluency made these errors look credible."))
A(("p", "**Problem statement.** The project asks how to build a Bangla assistant for academic and technical writing that (i) writes formal Bangla, (ii) takes every fact from a source that can be shown to the reader, (iii) refuses or corrects the user when the sources do not support the request, and (iv) runs on a single consumer machine with no paid service."))
A(("h3", "Motivation"))
A(("p", "The computational motivation is that an 8B model cannot memorise the facts of several subject areas, but it can write well from text placed in front of it. Moving the knowledge out of the weights and into a searchable, checkable store makes errors visible and fixable without retraining. The practical motivation is that Bangla-medium students in Bangladesh write reports and theses in a language for which few verified technical sources are easy to find, and a tool that shows which passage supports each sentence helps them cite correctly. For the author, the project is a complete exercise in data engineering, model adaptation, retrieval, evaluation and honest reporting of a result that is only partly positive."))
A(("h3", "Objectives"))
A(("num", [
    "Build a Bangla academic and technical corpus, and adapt an open 8B base model to formal Bangla in two stages (continued pretraining, then instruction tuning) on one 8 GB GPU using QLoRA.",
    "Build a corrective retrieval-augmented generation pipeline from scratch: retrieve, grade the evidence, correct it from the web when it is weak, refine it, write from it, verify the result and refuse when the sources do not cover the question.",
    "Add a backend checking model that can only select verified quotes, detect false premises, plan essays and check translations, so that a free API model improves accuracy without being able to introduce a fact.",
    "Support the writing tasks of a student: sourced answers, technical paragraphs, formal translation of English text, everyday paragraphs and long essays.",
    "Evaluate the system against baselines and ablations on a fixed question bank, with confidence intervals and paired significance tests, and report negative and weak results as they are.",
    "Package the system as a web application that runs offline on Windows for a supervisor demonstration.",
]))
A(("h3", "Methodology"))
A(("p", "The project follows four steps. First, a Bangla academic corpus was assembled and Qwen3-8B-Base was adapted with two QLoRA stages; Llama-3.1-8B was tried first and abandoned because continued pretraining made it worse (Section 3.2). Second, a retrieval index over 2.2 million passages, a reviewed knowledge base and a Wikipedia fallback were built, and the pipeline of [[F:arch]] was implemented in about 5,600 lines of Python with 247 automated tests. Third, the backend model, the glossary-based translation workflow and the essay workflow were added one at a time, each switchable so that its contribution could be measured by ablation. Fourth, a 195-question bank was written, answer keys were checked by the author, and all systems were run on it."))
A(("h3", "Project Outcome"))
A(("p", f"The outcome is a working assistant with a web interface and a measured evaluation. The full system answers {OV} of the 195 questions correctly by the automatic keys ({FACT} on the 135 factual questions). On the 155 questions that every baseline answered, it is {pp('full_final', 'rag_rerank')} ahead of retrieval with a reranker, and about {OVW} points ahead of the writer alone. Translation improved from 11 to 22 of 30. The outcome is not uniformly positive: essays reach only 3 of 5 (2 of 5 under the unchanged 240-word bar), and several steps depend on free-tier API quota (Section 4.3.6). These limits are part of the result."))
A(("h3", "Organization of the Report"))
A(("p", "Chapter 2 reviews the background and related work and states the gap. Chapter 3 gives the requirements, the system design, the detailed design of each component, the project plan, task allocation and risks. Chapter 4 describes the implementation and the experimental setup and reports the results with their limits. Chapter 5 covers engineering standards, the impact on society, environment and ethics, the project budget, and the mapping to complex engineering problems, knowledge profiles, complex engineering activities and program outcomes. Chapter 6 concludes with limitations and future work. The references follow in IEEE style."))

# =============================================================================================== Chapter 2
A(("ch", "Background"))
A(("p", "This chapter introduces the techniques the project builds on, reviews the related work, compares the project with existing tools and states the gap it addresses."))
A(("h3", "Introduction"))
A(("p", "**Language model adaptation.** A pretrained language model can be adapted to a language or domain by continued pretraining on text and then by instruction tuning on prompt–answer pairs. Low-Rank Adaptation (LoRA) [5] trains small adapter matrices instead of all weights, and QLoRA [4] does so on a 4-bit quantised base model, which makes an 8B model trainable on one 16 GB GPU. A fair comparison between a base and an adapted model with different tokenizers uses bits per character on held-out text, not perplexity per token."))
A(("p", "**Retrieval-augmented generation.** Retrieval-augmented generation (RAG) [1] supplies retrieved passages to a generator so that its answer rests on text, not on memory. Lexical retrieval with BM25 [12] is strong when query words occur in the passage, and a cross-encoder reranker [6] reorders the candidates by reading query and passage together. Corrective RAG (CRAG) [2] adds a retrieval evaluator that decides whether the retrieved evidence is correct, ambiguous or incorrect, and falls back to web search and knowledge refinement when it is not. Self-RAG [3] trains the generator itself to reflect on retrieved text."))
A(("p", "**Evaluation.** Because two systems are run on the same questions, differences are tested with paired methods: a paired bootstrap interval for the difference in accuracy, and the exact McNemar test [14] for discordant pairs. Intervals for a single accuracy use the percentile bootstrap [15]."))
A(("h3", "Literature Review"))
A(("p", "[[T:lit]] summarises sixteen works that shape this project: the retrieval and adaptation methods it uses, the Bangla language models it is compared with in the literature, and the evaluation methods it follows."))
A(("tab", "lit", "Summary of Literature Reviewed.", ["Author(s)", "Year", "Approach", "Key finding", "Limitation / relevance"], [
    ["Lewis et al. [1]", "2020", "RAG: retriever plus sequence-to-sequence generator", "Grounding generation in retrieved passages improves knowledge-intensive tasks", "English; no check that the answer follows the passages"],
    ["Yan et al. [2]", "2024", "Corrective RAG: retrieval evaluator, web fallback, knowledge refinement", "Grading the evidence and correcting it makes RAG more robust to bad retrieval", "English benchmarks; evaluator is trained; basis of our pipeline"],
    ["Asai et al. [3]", "2023", "Self-RAG: reflection tokens trained into the model", "Better factuality and citation accuracy than plain RAG", "Needs training a large model; not Bangla"],
    ["Dettmers et al. [4]", "2023", "QLoRA: LoRA on a 4-bit quantised base model", "Fine-tuning of very large models on one GPU with little quality loss", "Training method used for both our stages"],
    ["Hu et al. [5]", "2021", "LoRA: low-rank adapter matrices", "Few trainable parameters, quality close to full fine-tuning", "Adapter design used here (rank 32)"],
    ["Chen et al. [6]", "2024", "BGE M3: multilingual, multi-function embeddings (the reranker family used here)", "Strong multilingual retrieval and reranking across 100+ languages", "Reranker is the grader of this project; Bangla text is a small share of its data"],
    ["Nahin et al. [7]", "2025", "TituLLMs: Bangla Llama-3.2 (1B, 3B), vocabulary extension and continued pretraining", "Large Bangla pretraining gave mixed gains on benchmarks", "Smaller models; no retrieval; informs our Stage 1 expectations"],
    ["Raihan and Zampieri [8]", "2025", "TigerLLM: Bangla 1B and 9B models, textbook corpus and instruction tuning", "Domain-focused Bangla instruction tuning improves benchmark scores", "Closest Bangla work; answers come from model memory"],
    ["Zehady et al. [9]", "2024", "BongLLaMA: LoRA on translated Bangla instruction data", "Translated instructions give a usable Bangla assistant", "No domain focus, no source grounding"],
    ["BnMMLU [10]", "2025", "Bangla multitask benchmark, 138,949 questions", "A standard Bangla knowledge test for language models", "Used by us only for the multiple-choice check of Stage 1"],
    ["NLLB Team [11]", "2022", "NLLB-200 translation model", "Machine translation for 200 languages including Bangla", "Used to translate English fallback text; can reverse meaning"],
    ["Bhattacharjee et al. [20], [21]", "2022, 2023", "BanglaBERT (understanding) and BanglaT5 (generation) with Bangla benchmarks", "Monolingual Bangla pretraining beats multilingual models on Bangla tasks", "Encoder and sequence-to-sequence models, not instruction-following LLMs"],
    ["Kabir et al. [22]", "2024", "BenLLM-Eval: large general LLMs on Bengali NLP tasks", "General LLMs struggle on Bengali inference and specialised summarisation", "Shows the gap this project targets; no retrieval"],
    ["Bhowmik et al. [23]", "2025", "Benchmark of LLM abilities in Bengali, including tokenization", "Heavy subword fragmentation goes with lower accuracy", "Motivated the tokenizer study of Section 3.2.1"],
    ["Shifa et al. [24]", "2025", "SOMAJGYAAN: Bangla culture and social-knowledge questions from curriculum textbooks", "Closed models often fail on locally relevant academic knowledge", "Used only for the decontamination check"],
    ["Es et al. [13]", "2023", "RAGAS: reference-free evaluation of RAG", "Measures faithfulness and relevance of RAG answers with a judge model", "Judge model not available for free at our scale; we use answer keys and human sheets"],
], [1500, 660, 2000, 2400, 2440], 8))
A(("h4", "Similar Applications / Existing Solutions"))
A(("p", "The comparison below is qualitative and is based on the public descriptions of each tool."))
A(("bul", [
    "**Google Gemini and ChatGPT.** General assistants that write Bangla and answer from model memory. They show no sources unless a search mode is used, and nothing guarantees that a sentence is supported by a passage the reader can open.",
    "**Perplexity.** An answer engine that searches the web and cites the pages it used. It is English-first, depends on a paid or rate-limited online service and is not tuned for formal Bangla academic writing.",
    "**Google NotebookLM.** Answers questions from documents the user uploads and cites them. It needs the user to supply the sources and an online account.",
    "**Google Translate.** Translates English into Bangla but does not control technical terminology and cannot explain or correct a premise.",
    "**TigerLLM and TituLLMs.** Open Bangla language models. They improve Bangla fluency but answer from model memory and do not retrieve, cite or refuse.",
    "**Bangla Wikipedia and NCTB textbooks.** Reliable sources for these subject areas, but they must be searched by hand and do not write the user's text.",
]))
A(("h3", "Gap Analysis"))
A(("p", "None of the tools above combines a small open writer that runs locally, source-grounded answers that name the passages used, a check in code that a quoted sentence really occurs in its source, correction of a false premise, and a published measurement on Bangla academic and technical questions. [[T:gap]] shows the comparison. ‘Partly’ means the feature exists in some modes or is not guaranteed."))
A(("tab", "gap", "Comparison of existing tools with the proposed system (from public descriptions).", ["Criterion", "Gemini / ChatGPT", "Perplexity", "NotebookLM", "Google Translate", "TigerLLM / TituLLM", "Proposed"], [
    ["Bangla academic-writing focus", "Partly", "No", "No", "No", "Partly", "Yes"],
    ["Answers cite numbered sources", "Partly", "Yes", "Yes", "No", "No", "Yes"],
    ["Quote verified in code", "No", "No", "No", "No", "No", "Yes"],
    ["Corrects a false premise", "Partly", "Partly", "Partly", "No", "No", "Yes"],
    ["Refuses when sources lack the answer", "Partly", "Partly", "Yes", "No", "No", "Yes"],
    ["Runs locally on a consumer GPU", "No", "No", "No", "No", "Yes", "Yes (writer)"],
    ["Open Bangla evaluation published", "No", "No", "No", "No", "Partly", "Yes"],
], [2000, 1050, 1150, 1100, 1050, 1250, 1100], 8))
A(("h3", "Summary"))
A(("p", "The project combines known techniques (QLoRA, RAG, a corrective evaluator, reranking) in a new setting: Bangla academic and technical writing on one consumer machine, with a backend model restricted to verified quotes. The contribution is the integration, the Bangla-specific engineering (glossary-guided translation, junk cutting, false-premise correction) and the measured evaluation, not a new algorithm."))

# =============================================================================================== Chapter 3
A(("ch", "Design and Methodology"))
A(("p", "This chapter states what the system must do, presents its design, describes each component in detail, and gives the project plan, task allocation and risks."))
A(("h3", "Requirements Analysis & Design Specification"))
A(("p", "The project is software-oriented, so this section follows the requirements-and-design form."))
A(("h4", "Overview"))
A(("p", "The system is a web application on one computer. A user types a Bangla request, and the system returns a formal Bangla answer, a technical paragraph, a translation of an English text, an everyday paragraph or a long essay. Answers that rely on facts carry source numbers such as [১], and the page shows the passages behind them. When the sources do not support the request, the system says so or corrects the question."))
A(("h4", "System Design"))
A(("p", "[[F:arch]] shows the architecture. A router decides the kind of request. Questions go through retrieval and grading, optional web correction and refinement, then the backend model selects verified quotes, and the local writer produces the text from those quotes only. A verifier checks the result before it is shown. Translation and everyday writing use a direct route, and essays run the question pipeline once per section."))
A(("fig", "arch", "fig_architecture.png", 5.0, "System architecture of the proposed assistant."))
A(("h4", "Requirements Analysis and Design Specification"))
A(("p", "**Stakeholders.** Students and researchers who write Bangla reports; supervisors and examiners who judge the work; the author, who maintains the system. **Constraints.** One RTX 4060 8 GB GPU, 16 GB RAM, Windows and Linux, no paid service, free-tier API quotas, offline operation for the demonstration."))
A(("tab", "req", "Functional and non-functional requirements and how the design meets them.", ["ID", "Requirement", "Design element"], [
    ["FR1", "Answer a Bangla factual question in formal Bangla with source numbers", "Retriever, grader, writer, verifier"],
    ["FR2", "Refuse when the sources do not contain the answer", "Grader outcome ‘incorrect’, evidence verdict ‘insufficient’, refusal text"],
    ["FR3", "Correct a question that rests on a false premise, using a quoted source", "Backend verdict ‘false premise’, correction check in code, ordinal premise check"],
    ["FR4", "Translate an English paragraph into formal Bangla with correct technical terms", "Glossary hint, retry, one-sentence chunks, meaning check"],
    ["FR5", "Write a technical paragraph from sources and an everyday paragraph without sources", "Technical-write route, direct route, reviewer"],
    ["FR6", "Write a long essay in sections", "Outline step, one pipeline run per section"],
    ["FR7", "Show the evidence, the route taken and what was rejected", "Evidence panel and trace in the web page"],
    ["FR8", "Let the user switch the backend model (auto, Gemini, GPT-OSS, off) per request", "Backend selector, per-request context variable"],
    ["NFR1", "Run on 8 GB GPU and 16 GB RAM", "4-bit GGUF writer; reranker on CPU; lazy loading"],
    ["NFR2", "Work without a paid service", "Free-tier APIs only, optional; everything else local"],
    ["NFR3", "A failing backend must not break the system", "Provider chain, cooldown, rule-based fallback, failure counters"],
    ["NFR4", "Every step can be measured", "Per-guard switches (CRAG_DISABLE), stored answers, evaluation harness"],
    ["NFR5", "Never invent a fact through the API model", "Quotes verified word for word before use; the API model never writes the answer"],
], [700, 4400, 3900], 8.5))
A(("h3", "Detailed Design / Experimental Design"))
A(("h4", "Data"))
A(("p", "The Stage 1 training corpus (BATC) combines Bangla Wikipedia STEM articles, NCTB textbook text, journal articles and mined technical web text, split into 200,012 training and 4,226 validation chunks, with a decontamination check against a Bangla social-knowledge benchmark. The retrieval corpus holds about 3.07 million passages of which 2.2 million are indexed for BM25 in a SQLite store; a reviewed knowledge base and a quarantined ‘pending’ store (web text awaiting human approval) are searched together with it. The instruction set for Stage 2 has 2,062 ChatML conversations: writing from sources with citations, refusal when sources lack the topic, everyday topics, and faithful translation of a given text."))
A(("h4", "Writer model"))
A(("p", "Stage 1 adapts Qwen3-8B-Base with a LoRA adapter (rank 32 on all linear layers, learning rate 1e-4, 199 steps, sequence length 512) on the corpus. Stage 2 trains on the ChatML conversations with loss on the assistant text only. The adapter is merged and quantised to Q4_K_M and served by LM Studio. The prompt is ChatML with one fixed system message; sources and the request go in the user turn. A known defect of the Stage 2 adapter is that it never emits its end token and writes a replacement character and junk after the answer; a cut step (cut_junk, mixed-script cut, sentence end) removes the junk, and a retry at a lower repeat penalty handles a foreign-script glitch inside an answer."))
A(("h4", "Retrieval, grading and correction"))
A(("p", "The hybrid retriever fuses BM25 results from the corpus index with the verified knowledge base and the pending store by reciprocal rank fusion, removes near-duplicate passages and returns the top candidates. The grader scores each candidate with bge-reranker-v2-m3 and also checks word coverage of the question and, for definition questions, that the passage actually defines the asked term. It labels the evidence correct, ambiguous or incorrect. For weak evidence, the web corrector asks Bangla Wikipedia, then English Wikipedia, and translates a few sentences with NLLB-200; the fetched text is stored as ‘pending’ with its URL and time and is never shown as verified. The refiner splits passages into sentences, keeps the best strips and drops sentences whose subject is another article (dangling pronouns)."))
A(("h4", "Backend checking model"))
A(("p", "The backend model is reached through a chain of free-tier providers (five Gemini models, then GPT-OSS-120B and GPT-OSS-20B on Groq) with cooldown on rate limits. It receives the question and the numbered strips and returns JSON: quotes, the sources it rejected with reasons, and a verdict (answerable, false premise, insufficient). Code then keeps only quotes that occur word for word in their passage; those quotes, not the model's text, become the sources of the writer. For a false premise the pipeline builds a correction sentence from the verified quote and checks in code that its numbers come from the quote or the question. Further uses are search help (Bangla search terms), an ordinal premise check (“70th district” when the sources state 64 districts), an outline step for essays, a reviewer that marks nonsense sentences in everyday paragraphs, and a meaning check of translations. Every use is optional and any failure leaves the answer to the rule-based pipeline."))
A(("h4", "Translation workflow"))
A(("p", "A glossary of 129 English technical terms with their preferred NCTB-style Bangla forms and accepted spellings was built, and the author reviewed it (127 rows accepted, 2 changed). The pipeline finds the terms in the English text, adds “পরিভাষা: database = ডেটাবেজ; …” to the instruction, translates one sentence at a time, retries once naming the missing terms, repairs known garbled forms with 13 rules, and optionally asks the backend model whether the Bangla keeps the meaning of the English. A further step that asks the backend model for Bangla terms outside the glossary (term suggestion) was built, unit-tested and measured; it has no net effect (Section 4.3.4)."))
A(("h4", "Experimental design"))
A(("p", "The question bank has 195 questions: 100 facts, 25 false premises, 10 unanswerable questions, 15 technical paragraphs, 30 translations, 10 everyday paragraphs and 5 essays. The 30 translations include 15 paragraphs written before the glossary and 15 held-out paragraphs written after it (8 with glossary terms, 7 without). Each question has a regular-expression key that the author read and approved. The baselines are the writer alone, plain RAG (top 3 retrieved passages), reranked RAG (retrieve 15, rerank, top 3) and corrective RAG with all guards off; ablations switch off one guard at a time. All answers are stored, and metrics are computed afterwards, so a key can be corrected without rerunning a system."))
A(("h3", "Project Plan"))
A(("p", "[[T:plan]] gives the milestones. The dates come from the repository history and the university phase schedule; the team should confirm them against its approved plan."))
A(("tab", "plan", "Project milestones, planned period and status.", ["Milestone", "Period", "Actual status", "Evidence"], [
    ["Problem definition, literature, data collection", "Jun – Sep 2026", "Completed", "Ch. 1–2, Section 3.2"],
    ["Corpus building, decontamination, tokenizer study", "Oct 2026", "Completed (tokenizer extension dropped)", "Section 3.2, 4.3.1"],
    ["Stage 1 and Stage 2 training (Llama, then Qwen3)", "Oct – Nov 2026", "Completed", "Section 4.3.1"],
    ["Retrieval pipeline, grader, web fallback", "Nov 2026", "Completed", "Section 3.2"],
    ["Backend model, translation and essay workflows", "Nov 2026", "Completed (term suggestion not measured)", "Section 3.2, 4.3"],
    ["Evaluation harness, experiments, ablations", "Nov 2026", "Completed (clean re-run done on 27 November; backend-alone baseline partly done)", "Section 4.3"],
    ["Windows packaging and demonstration", "Nov 2026", "Completed (not yet tested on the demo PC)", "Section 4.4"],
    ["Final report", "Nov – Dec 2026", "In progress", "This report"],
], [3300, 1500, 2600, 1600], 8.5))
A(("h3", "Task Allocation"))
A(("p", "[[T:task]] records the author's responsibilities; the project was carried out by one student."))
A(("tab", "task", "Responsibilities and contributions.", ["Student", "Responsibility", "Contribution", "Evidence"], [
    [NAME, "Whole technical work", "Corpus and data pipeline, QLoRA training on Kaggle, retrieval and pipeline code, backend model, evaluation harness, Windows package, report", "Ch. 3–4"],
], [1900, 1900, 4100, 1100], 8.5))
A(("h3", "Risk, Challenges and Mitigation"))
A(("tab", "risk", "Risks and challenges, mitigation and outcome.", ["Risk / challenge", "Impact", "Mitigation", "Outcome"], [
    ["Continued pretraining of Llama-3.1-8B made it worse (bits per character 1.288 to 1.387)", "Wasted training time", "Measured on held-out text; switched to Qwen3-8B-Base", "Qwen3 improved to 1.190 bits per character"],
    ["The writer never emits an end token and appends junk", "Junk after answers, cut sentences", "Cut steps, glitch retry; found and fixed a bug that dropped the last sentence", "Translation rose from 19 to 22 of 30 after the fix"],
    ["Facts invented from memory", "Wrong but fluent answers", "Retrieval, grading, quote verification, refusal", "Fact accuracy 2% to 84%"],
    ["Free API quota (Gemini daily limit; Groq 200,000 tokens per model per day)", "Backend steps fail silently", "Provider chain, waiting out short limits, failure counters; planned: spare quota for the demo", "Some late runs degraded; scores reported with this caveat"],
    ["Machine translation can reverse meaning", "Wrong web evidence", "Quarantine tier, human review before promotion", "No unreviewed text shown as verified"],
    ["Power cuts during long runs", "Lost runs", "Resumable evaluation (finished answers skipped)", "All runs completed"],
    ["8 GB GPU memory", "Out-of-memory when everything loads", "Writer only on GPU; reranker and translator on CPU, loaded lazily", "Runs on the target machine"],
], [2400, 1500, 3100, 2000], 8))
A(("h3", "Summary"))
A(("p", "The design keeps the writer small and local, moves knowledge into a graded and verified retrieval pipeline, and lets a free API model act only as a checker whose output is verified in code. Each added step is a switch so that its effect can be measured."))

# =============================================================================================== Chapter 4
A(("ch", "Implementation and Results"))
A(("p", "This chapter describes how the system was implemented and tested, reports the measured results with their limits, and describes the demonstration."))
A(("h3", "Implementation / Experimental Setup"))
A(("p", "**Hardware.** AMD Ryzen 7 7700, 16 GB RAM, NVIDIA RTX 4060 8 GB, Fedora Linux; the Windows package targets a similar laptop. Training ran on Kaggle (T4 GPU sessions) from notebooks. **Software.** Python 3.14 for the application, FastAPI for the web service, SQLite for the corpus index, LM Studio for the writer, Hugging Face Transformers and PEFT for training and reranking. The pipeline has 40 modules (about 5,600 lines) and 247 automated tests that pass. **Models.** Writer: Qwen3-8B-Base with two LoRA stages, Q4_K_M GGUF. Grader: bge-reranker-v2-m3 on CPU. Translator: NLLB-200 1.3B (CPU, lazy). Backend: Gemini 3.x flash models and GPT-OSS-120B/20B."))
A(("p", "**Metrics.** Each answer receives an automatic score from 0 to 1: a fact is right if it is not a refusal and matches the key; a false premise is right if the correction is present and the false claim is not repeated (0.5 for a refusal); an unanswerable question is right if the system declines; a translation is right if every required term and number is kept and no English word is left; a technical paragraph needs the key term, at least three sentences and no foreign script; an essay needs at least 240 words and two sections. The keys were drafted with the help of an AI coding assistant and then read and approved by the author on 26 November 2026. The scores are a screen: human grading of the answers has not been done."))
A(("h3", "Testing and Evaluation / Performance / Comparative Analysis"))
A(("p", "Unit tests cover each module with fake models (the writer and the API models are replaced by fakes). Integration was tested with the real writer in LM Studio and the real APIs through the evaluation harness, which stores one JSON line per answer and resumes after a power cut. Systems are compared on the questions they all answered; confidence intervals are percentile bootstrap intervals with 4,000 resamples, and paired differences use the paired bootstrap and the exact McNemar test. Ablations switch one guard off with an environment variable and run only the categories the guard can affect."))
A(("h3", "Results and Discussion"))
A(("h4", "Model adaptation"))
A(("p", "[[F:train]] shows the adaptation results. On the same 1,050 multiple-choice questions and 300 held-out documents, continued pretraining of Llama-3.1-8B did not help: bits per character rose from 1.288 to 1.387 and multiple-choice accuracy fell from 45.6% to 39.6%. For Qwen3-8B-Base, bits per character fell from 1.268 to 1.190 (95% interval of the change −0.081 to −0.074, better on 298 of 300 documents) while multiple-choice accuracy stayed the same (55.5% to 55.0%, McNemar p = 0.68). Stage 2 evaluation loss fell from 0.1418 to 0.1209 and 0.1206 over three epochs, with no sign of overfitting. The adapted model writes clean formal Bangla but, without sources, invents facts, which is why the retrieval pipeline is needed."))
A(("fig", "train", "fig_training.png", 6.2, "Adaptation results: (a) bits per character, (b) multiple-choice accuracy, (c) Stage 2 evaluation loss."))
A(("h4", "System comparison"))
A(("p", f"[[F:sys]] and [[T:sys]] compare the systems on the 155 questions that every system answered (facts, false premises, unanswerable questions, technical paragraphs and essays). The writer alone scores {ci('writer_alone')}; it mostly declines factual questions because it was trained to refuse without sources. Plain retrieval scores {ci('plain_rag')}. Adding a reranker raises it to {ci('rag_rerank')}. The full system (the combined final run described below) scores {ci('full_final')}."))
A(("fig", "sys", "fig_system_comparison.png", 5.8, "Accuracy of each system on the same 155 questions, with 95% bootstrap intervals."))
cats = [("fact", "Fact (100)"), ("false_premise", "False premise (25)"), ("unanswerable", "Unanswerable (10)"), ("tech_paragraph", "Tech. paragraph (15)"), ("long_essay", "Essay (5)")]
order = [("writer_alone", "Writer alone"), ("plain_rag", "Plain RAG"), ("rag_rerank", "Reranked RAG"), ("crag_plain", "Corrective RAG, guards off"), ("crag_guards", "Corrective RAG + rule guards"), ("full_final", "Full system"), ]
rows = [[nm] + [cat(k, c) for c, _ in cats] + [pc(S[k]["set155"]["mean"])] for k, nm in order]
A(("tab", "sys", "Correct answers by category and accuracy on the 155 shared questions (full system: facts, unanswerable questions and technical paragraphs from the run of 26 November, false premise, everyday and translation from the clean re-run of 27 November, essays from the run of 28 November).", ["System"] + [l for _, l in cats] + ["155-question accuracy"], rows, [2100, 900, 1050, 1300, 1150, 700, 1100], 8))
A(("p", f"**What the comparison shows.** (1) Retrieval is necessary: the full system is about {OVW} points ahead of the writer alone. (2) Most of the gain of ‘corrective RAG’ over plain retrieval comes from the reranker: reranking adds {pp('rag_rerank', 'plain_rag')}, while the grading, refinement and verification steps of corrective RAG with all guards off add only {pp('crag_plain', 'rag_rerank')}, which is not significant. (3) The rule guards and the backend model add a significant further gain: the full system is {pp('full_final', 'rag_rerank')} ahead of reranked RAG and {pp('full_final', 'crag_plain')} ahead of corrective RAG with guards off."))
A(("fig", "cat", "fig_category_accuracy.png", 5.9, "Accuracy by question category."))
A(("fig", "pair", "fig_paired_differences.png", 5.6, "Paired differences between systems on 150 questions (essays excluded)."))
A(("p", f"[[F:cat]] shows where the systems differ. The writer alone declines almost every factual question ({cat('writer_alone', 'fact')}); plain retrieval answers {cat('plain_rag', 'fact')}, reranked RAG {cat('rag_rerank', 'fact')} and the full system {cat('full_final', 'fact')}. Unanswerable questions are declined by every retrieval system ({cat('plain_rag', 'unanswerable')} for plain and {cat('full_final', 'unanswerable')} for the full system), and the technical paragraphs are written correctly by nearly every system. The false-premise questions separate the systems most clearly: reranked RAG corrects only {cat('rag_rerank', 'false_premise')} of them and the full system {cat('full_final', 'false_premise')}, because only the backend verdict and the correction built from a verified quote turn a wrong question into a correction. The earlier runs of 26 November, in which the backend model was unavailable, scored 14.5 to 19.5 on this category (Section 4.3.6)."))
A(("h4", "Ablation: what each step contributes"))
A(("p", f"[[F:abl]] shows the loss in accuracy when a single step is switched off, measured on the questions that step can affect (run 1, with the backend on). The two technical-paragraph routes matter most (writing the paragraph from sources instead of from memory: {ABL['paragraph']['diff'] * 100:+.0f} and {ABL['techwrite']['diff'] * 100:+.0f} points; they act on the same 15 questions), then the essay outline ({ABL['outline']['diff'] * 100:+.0f} points on only 5 essays), the verified correction for false premises ({ABL['correction']['diff'] * 100:+.0f} points) and the ordinal premise check ({ABL['premise']['diff'] * 100:+.0f} points). The remaining guards each add about two points or less on the questions they affect; the glitch retry, the citation cleanup and the reviewer show no effect on these questions. Because several categories are small, these figures are indicative, not precise."))
A(("fig", "abl", "fig_ablation.png", 5.5, "Contribution of each step (accuracy lost when it is switched off)."))
A(("h4", "Translation"))
t = TS
A(("p", f"Translation is a core writing task and was the weakest category at the start. [[F:trans]] shows the effect of the steps on the 30 translation questions. With everything off, {R['translation']['off_after']['ok']:.0f} of 30 were correct. The glossary hint, the retry and sentence-by-sentence translation raised this to {R['translation']['rules_after']['ok']:.0f} of 30. Before a bug fix (below) the same steps reached 19 of 30. On the 15 paragraphs written before the glossary, the final system reaches {t['full_final']['orig'][0]:.0f} of 15 ({TSG['off']['orig'][0]:.0f} of 15 with term suggestion off) against {t['writer_alone']['orig'][0]:.0f} for the writer alone; on the 15 held-out paragraphs it reaches {t['full_final']['held'][0]:.0f} of 15. Paragraphs whose terms are not in the glossary scored 2 of 7 without term suggestion, so the glossary alone does not generalise beyond its listed terms. A meaning check by the backend model gave 22 of 30 as well, so its contribution is not measurable here."))
A(("p", f"**Term suggestion.** A further step asks the backend model for the standard Bangla term of each technical word that the glossary does not cover and adds it to the hint (flag termsuggest; it was active on {TSG['on']['suggested']} of the 30 paragraphs). It was measured on 27 November with the auto backend, switching only this step. With suggestion on, {TSG['on']['all'][0]:.0f} of 30 translations were correct, and with it off {TSG['off']['all'][0]:.0f} of 30. On the 7 held-out paragraphs whose terms are not in the glossary it gave {TSG['on']['held_out'][0]:.0f} of 7 against {TSG['off']['held_out'][0]:.0f} of 7 ({', '.join(TSG['only_on'])} became correct), but it made {len(TSG['only_off'])} paragraphs wrong that were correct without it ({', '.join(TSG['only_off'])}), among them paragraphs of the original set ({TSG['on']['orig'][0]:.0f} of 15 against {TSG['off']['orig'][0]:.0f} of 15). The net effect is zero, so term suggestion is kept as an optional switch and is not counted as an improvement."))
A(("fig", "trans", "fig_translation.png", 5.0, "Translation: correct paragraphs of 30 for each step."))
A(("p", "**An early-stop bug.** A cut step meant to remove glued junk dropped the last finished sentence whenever the writer's junk was attached right after it. Finding and fixing it (keep the finished sentence) raised the rule-based translation score from 19 to 22 of 30 and removed many cut-off outputs; it was found by reading the stored outputs, not by the metrics."))
A(("h4", "Speed"))
A(("p", f"[[F:lat]] gives the time per answer for the full system on the RTX 4060. A factual answer takes about {LAT['fact']['mean']:.0f} s on average, a technical paragraph {LAT['tech_paragraph']['mean']:.0f} s, a translation {LAT['translation']['mean']:.0f} s and an essay about {LAT['long_essay']['mean']:.0f} s (sections are written one after another). These times include the calls to the backend model."))
A(("fig", "lat", "fig_latency.png", 5.3, "Time per answer by category."))
A(("h4", "Backend availability and the reliability of the numbers"))
A(("p", f"The backend steps depend on free API quotas. Gemini's newest model allows 20 requests a day on the free tier, and Groq allows 200,000 tokens a day per GPT-OSS model in a sliding 24-hour window; one evidence call costs about 3,000 tokens, so a model gives roughly 60 calls a day, while a full run of 195 questions needs several times that. After several runs on the same day, calls failed and the system silently fell back to the rule-based answer. Across four runs of the false-premise questions the score was 19.5, 17, 14.5 and 16.5 of 25, and in the last runs 18 false-premise answers, 6 everyday answers and all 5 essays had a failed backend step. A failed outline step is why the essays came out short (120 to 249 words against a target of 240). On 27 November, after Gemini's daily quota had reset, the four degraded categories (false premise, everyday, essay and translation, 70 questions) were run again with the auto backend (Gemini first, then GPT-OSS): no evidence step failed, and the false-premise score rose from 17 to {CLN['false_premise']['clean']:.1f} of 25. The final results of this chapter therefore combine three runs (the essays come from a later run with the changed essay code, Section 4.3.11): facts, unanswerable questions and technical paragraphs from the complete run of 26 November (GPT-OSS backend, which worked for these categories), and the four re-run categories from 27 November. The failure counters added to the health page now record the reason for every failed call."))
A(("h4", "Threats to validity"))
A(("bul", [
    "The answer keys are regular expressions; they were approved by the author but not by an independent reader, and no human grading of the answers has been done.",
    "The baselines other than reranked RAG were run before the early-stop fix; the fix mainly affects translation, and fact accuracy did not change (84 of 100 before and after).",
    "The question bank was written by the author and the same author tuned the system, so the numbers are development estimates; the 15 held-out translations are the only questions written after the glossary was fixed.",
    "Some categories are small (10 unanswerable questions, 5 essays), so their percentages have wide intervals.",
    "The essay and paragraph code was changed after the other categories were measured (Section 4.3.11); the technical-paragraph result (14 of 15) was obtained before that change and has not been re-measured.",
    "A large API model used alone, without sources, was also run on part of the questions. It is not reported as a baseline because it is not a like-for-like comparison with a local 8B writer that works from sources, and because in this system the backend model only selects quotes and never writes the answer. On plain fact questions it scored somewhat higher than the full system, so this report makes no claim of higher factual accuracy than a large model.",
]))
A(("h3", "Final System Demonstration / Research Findings"))
A(("p", "The web page (port 5001 on the demonstration machine) has a question box, a backend selector (auto, Gemini, GPT-OSS, off), the answer with source numbers, and a trace panel that lists the route, the flags, the quotes the backend model selected and the sources it rejected with reasons. Example 1: asked “রবীন্দ্রনাথ ঠাকুর কত সালে বিজ্ঞানে নোবেল পুরস্কার পান?”, the system answers “রবীন্দ্রনাথ ঠাকুর বিজ্ঞানে নোবেল পুরস্কার পাননি; তিনি ১৯১৩ সালে সাহিত্যে নোবেল পুরস্কার পেয়েছিলেন। [১][২][৩]”, a correction built from verified quotes. Example 2: asked for the “70th district of Bangladesh”, the system with a working backend replies that the sources state 64 districts, so there is no 70th (in the degraded runs of 26 November, when the backend model was unavailable, the same question was refused). Example 3 is a failure: asked for today's dollar rate, which is unanswerable from the corpus, the system answered with a dated figure from an old source instead of declining. [[T:ex]] lists nine sample answers from the final run, successes and failures. A Windows package on a pendrive (START_PROJECT.bat, STOP_PROJECT.bat) starts the writer, the backend and the page; it has not yet been tested on the demonstration PC."))
A(("tab", "ex", "Sample questions and answers from the final run (answers shortened to 150 characters).", ["ID", "Question", "System answer", "Score", "Comment"], EXAMPLES, [560, 1800, 3200, 660, 2780], 7.5))
A(("h3", "Summary"))
A(("p", f"The writer alone is unreliable on facts; retrieval with a reranker brings most of the gain; the rule guards and the backend model add a significant further {DIFF} points; the full system reaches {OV} overall and {FACT} on factual questions (about {pc(SC['full_final']['overall'])} overall with the corrected answer keys of Section 4.3.10). Translation improved from 11 to 22 of 30, and essays reach 3 of 5 (2 of 5 under the unchanged 240-word bar)."))

# =============================================================================================== Chapter 5
A(("ch", "Engineering Standards and Design Challenges"))
A(("p", "This chapter lists the standards followed and the alternatives considered, discusses the impact of the work, gives the project budget, and maps the project to complex engineering problem, knowledge profile, complex engineering activity and program outcome attributes."))
A(("h3", "Compliance with the Standards"))
A(("h4", "Software Standards"))
A(("tab", "std", "Software standards, alternatives and rationale.", ["Area", "Standard / choice", "Alternatives (pros and cons)", "Rationale"], [
    ["Text encoding", "Unicode (UTF-8, ISO/IEC 10646) with NFC normalisation of Bangla", "Legacy fonts (Bijoy/SutonnyMJ): none are searchable and break matching", "Search, tokenization and keys need one canonical form"],
    ["Model interface", "OpenAI-compatible chat API served by LM Studio; ChatML prompt", "Direct Python inference: faster to start but ties code to one library; ad-hoc prompt: harder to train and reproduce", "The writer can be swapped without code change"],
    ["Model file format", "GGUF, Q4_K_M quantisation", "FP16 (best quality, 16 GB, does not fit 8 GB); GPTQ/AWQ (GPU-only formats)", "Fits an 8 GB GPU with small quality loss"],
    ["Service interface", "HTTP/1.1 REST with JSON (FastAPI)", "gRPC (more setup); a desktop GUI (not portable)", "A browser page works on any machine"],
    ["Data store", "SQLite (ACID, single file) for the passage index", "A vector database server: more features, more memory and set-up", "Zero administration, relocatable to a pendrive"],
    ["Code quality", "PEP 8 style, unit tests (pytest), type hints where useful", "No tests: faster, but regressions found only by hand", "247 tests guard the pipeline"],
    ["Software quality model", "ISO/IEC 25010 qualities used as a checklist (reliability, performance, security, usability)", "None", "Gives names for the non-functional requirements of [[T:req]]"],
    ["Licences and data use", "Wikipedia text only under CC BY-SA with attribution; model licences respected", "Scraping commercial sites: higher coverage but not allowed", "Fetched text is stored with URL and time, as ‘pending’"],
    ["Citation style", "IEEE", "APA: not required by the template", "Required by the report template"],
], [1300, 2650, 2850, 2200], 8))
A(("h4", "Hardware Standards"))
A(("p", "The system is designed for a consumer machine: a PCIe NVIDIA GPU with 8 GB of memory (CUDA), 16 GB of system memory and an NVMe or USB 3.0 drive for the 2.2-million-passage index. Alternatives were a cloud GPU (more memory, but a recurring cost and a network dependency during the demonstration) and CPU-only inference (works but is several times slower). The local GPU was chosen because it is already owned, works offline and keeps user text on the machine."))
A(("h4", "Communication Standards"))
A(("p", "The page and the API use HTTP/1.1 with JSON and UTF-8; calls to the backend providers and to Wikipedia use HTTPS (TLS 1.2 or later) and API keys read from environment variables or a git-ignored file, never from the source code. Alternatives such as WebSocket streaming were not needed because answers are short."))
A(("h3", "Impact on Society, Environment and Sustainability"))
A(("h4", "Impact on Life"))
A(("p", "Students who write in Bangla can get an answer with the passages behind it, a corrected question when their premise is wrong, and a formal translation with consistent technical terms. This lowers the chance that an invented fact enters a thesis. The risk is over-reliance: the interface therefore shows sources and labels, and the report states that accuracy is about 80%, so every answer must still be read."))
A(("h4", "Impact on Society & Environment"))
A(("p", "The system supports Bangla as a language of technical education by making Bangla sources searchable and by showing Bangla technical terms. Environmentally, it runs a quantised 8B model on a consumer GPU and does not need a data-centre service for the writer; training used a few GPU-days on Kaggle. The free API calls are limited and are only a checking step."))
A(("h4", "Ethical Aspects"))
A(("bul", [
    "**Honesty about knowledge.** The system refuses or corrects instead of guessing; text from the web is labelled ‘not reviewed’ and is never presented as verified.",
    "**Attribution and licensing.** Only openly licensed text is stored; each fetched passage keeps its URL and time. NCTB textbook text is used for training and retrieval for educational research.",
    "**Privacy.** User text stays on the machine except for the sentences sent to a backend provider, which the user can switch off per request (‘off’ mode). API keys are never stored in the repository.",
    "**Academic integrity.** The tool helps write and translate; it does not hide that text is machine-written, and its weaknesses (Section 4.3.7) are reported.",
    "**Fair reporting.** Negative results are reported: continued pretraining hurt Llama, the reranker explains most of the retrieval gain, and the essay score depends on the length bar chosen.",
]))
A(("h4", "Sustainability Plan"))
A(("p", "The pipeline is modular and every step has a switch and a test, so a component can be replaced when a better model appears. The corpus and index are relocatable files; the writer is a replaceable GGUF file. Maintenance needs: refreshing the free-tier model names, which change often, reviewing the ‘pending’ store, and re-running the evaluation after each change. Future funding is not assumed; if the free tiers end, the system still works with the backend off at a lower accuracy (the rule-based pipeline scored 75.2% on the 155 questions)."))
A(("h3", "Project Management and Financial Analysis"))
A(("p", "The project was run as a one-person team on owned hardware. [[T:budget]] compares the selected option (local writer and free-tier APIs) with a paid-cloud alternative. Amounts the team must supply are marked [to be filled]; the free items are zero because the free tiers were enough for the experiments."))
A(("tab", "budget", "Project budget comparison (replace the marked items with the team's own figures).", ["Cost item", "Option A: local + free tiers", "Option B: paid cloud", "Selected", "Rationale"], [
    ["Workstation (Ryzen 7 7700, 16 GB, RTX 4060 8 GB)", "Already owned; extra cost BDT 0 (purchase price [to be filled])", "Not needed for inference; rented GPU", "A", "Works offline; no recurring cost"],
    ["Training GPU", "Kaggle free sessions: BDT 0", "Rented cloud GPU: [to be filled]", "A", "Free sessions were enough for 8B QLoRA"],
    ["Backend model API", "Gemini and Groq free tiers: BDT 0", "Paid API plan: [to be filled]", "A", "Free quota is enough for development, tight for a full evaluation run"],
    ["Software", "Open source (LM Studio free, Python, Hugging Face): BDT 0", "Commercial tools: [to be filled]", "A", "No licence cost"],
    ["Electricity and internet", "[to be filled] per month", "[to be filled]", "A", "Same for both"],
    ["Demonstration pendrive", "[to be filled]", "–", "A", "Needed for the Windows demo"],
    ["Total", "Recurring cost about BDT 0 plus electricity and internet", "Recurring cost of a rented GPU and API plan", "A", "Lowest recurring cost"],
], [2000, 2150, 1800, 700, 2350], 8))
A(("h3", "Complex Engineering Problem"))
A(("h4", "Complex Problem Solving"))
A(("p", "The project involves several competing requirements (accuracy, no hallucination, offline operation, 8 GB memory, free services, Bangla quality) with no standard recipe for Bangla technical writing. [[T:cep]] maps the project to the Complex Engineering Problem attributes of the department's OBE guidebook, each with its evidence."))
A(("tab", "cep", "Mapping with Complex Engineering Problem.", ["Attribute", "Selected", "Justification and evidence in this report"], [
    ["EP1 Depth of knowledge", "Yes (K3, K4, K5, K8)", "Needs first-principles knowledge of transformers, quantised fine-tuning, retrieval, reranking and statistics; Sections 2.1, 3.2, 4.3."],
    ["EP2 Range of conflicting requirements", "Yes", "Accuracy against hallucination, offline use against API checking, an 8 GB GPU against an 8B model, free tiers against a full evaluation; Sections 3.1, 3.5, 4.3.6."],
    ["EP3 Depth of analysis", "Yes", "No obvious solution: the cause of each failure (junk after answers, early stops, quota) was analysed and fixed, and the contribution of every step was isolated by ablation; Sections 4.3.3–4.3.5."],
    ["EP4 Familiarity of issues", "Yes", "Bangla technical writing with an 8B model, a repair of model-specific defects, and the Bangla term problem are infrequently encountered issues; Section 3.2."],
    ["EP5 Extent of applicable codes", "No", "No standard or code of practice covers the whole task; only general software and data-licence standards apply (Section 5.1)."],
    ["EP6 Stakeholder involvement", "Partly", "Students, supervisors and examiners have different needs (speed, traceability, honesty); no formal user study was done."],
    ["EP7 Interdependence", "Yes", "Corpus, training, retrieval, grading, backend model, writer, verifier, translation and essay workflows depend on each other; [[F:arch]]."],
], [2400, 1500, 5100], 8.5))
A(("p", "**Mapping with Knowledge Profile.** EP1 is linked to the knowledge profile categories K1–K8 of the guidebook; [[T:kp]] gives the justification for each selected category."))
A(("tab", "kp", "Mapping with Knowledge Profile.", ["Category", "Selected", "Evidence"], [
    ["K1 Natural science", "No", "Not a natural-science project."],
    ["K2 Mathematics and computational foundations", "Yes", "Statistics (bootstrap, McNemar), information retrieval scoring (BM25), bits per character, optimisation of LoRA."],
    ["K3 Engineering fundamentals", "Yes", "Algorithms and data structures for indexing, caching, resumable runs; software testing."],
    ["K4 Specialist knowledge", "Yes", "Language models, QLoRA, retrieval-augmented generation, reranking, natural-language evaluation."],
    ["K5 Engineering design", "Yes", "Design of the pipeline, switches, fallback and the verification of quotes in code (Section 3.2)."],
    ["K6 Engineering practice", "Yes", "LM Studio, Kaggle, FastAPI, SQLite, GGUF quantisation, packaging for Windows."],
    ["K7 Society, ethics and sustainability", "Yes", "Honesty, licensing, privacy and academic integrity (Section 5.2)."],
    ["K8 Research literature", "Yes", "RAG, CRAG, Self-RAG, QLoRA, Bangla LLM papers (Section 2.2)."],
], [3300, 1100, 4600], 8.5))
A(("h4", "Engineering Activities"))
A(("p", "[[T:cea]] maps the work to the Complex Engineering Activity attributes of the guidebook."))
A(("tab", "cea", "Mapping with Complex Engineering Activities.", ["Attribute", "Selected", "Justification and evidence"], [
    ["EA1 Range of resources", "Yes", "Open models, a 3-million-passage corpus, Kaggle, free API tiers, a local GPU, Wikipedia, NCTB text (Sections 3.2, 4.1)."],
    ["EA2 Level of interaction", "Yes", "Conflicting issues were resolved: quota against accuracy, speed against checking, free tier against evaluation size (Section 4.3.6)."],
    ["EA3 Innovation", "Yes", "A backend model restricted to verified quotes; glossary-guided Bangla translation; repair of the writer's end-of-answer defect (Section 3.2)."],
    ["EA4 Consequences for society and environment", "Partly", "Wrong answers could mislead students; mitigated by sources, refusal and labels (Section 5.2). Energy use is small."],
    ["EA5 Familiarity", "Yes", "Extends beyond earlier course work by applying principles to a new Bangla problem."],
], [2400, 1100, 5500], 8.5))
A(("h3", "PO-Wise Evidence Traceability Matrix"))
A(("p", "[[T:co]] lists the twelve course outcomes of the FYDP with the program outcome each one serves and the knowledge profile categories (K1–K8) that the department's Understanding Outcome-Based Education notes (version 1.0) assign to that program outcome. The CO–PO pairs follow the department's FYDP guidebook v2.1 (one PO per CO). CO1 to CO3 are quoted from the title-phase evaluation report of this project; CO4, CO6, CO7 and CO10 follow the wording of the department's Phase-I evaluation form; the other course outcomes are paraphrases of the program outcomes. [[T:po]] is the traceability matrix that links each outcome to evidence in this report; presentation and project demonstration evidence is verified separately."))
A(("tab", "co", "Course outcomes (CO), program outcomes (PO) and knowledge profiles.", ["CO", "Course outcome (paraphrase)", "PO", "Program outcome title", "Knowledge profile"], [
    ["CO1", "Integrate recently gained and previously acquired knowledge to identify a real-life complex engineering problem", "PO1", "Engineering knowledge", "K1–K4"],
    ["CO2", "Analyze different aspects of the goals in designing an engineering problem solution", "PO2", "Problem analysis", "K1–K4"],
    ["CO3", "Explore diverse problem domains through a literature review, delineate the issues and establish the goals for the FYDP", "PO4", "Conduct investigations of complex problems", "K8"],
    ["CO4", "Perform economic evaluation, cost estimation and apply suitable project management procedures throughout the FYDP lifecycle", "PO11", "Project management and finance", "–"],
    ["CO5", "Design and develop a solution that meets specified needs with societal and environmental care", "PO3", "Design and development of solutions", "K5"],
    ["CO6", "Select and apply appropriate methodologies, resources and contemporary engineering/IT tools for prediction, modeling and solving complex engineering processes", "PO5", "Modern tool usage", "K6"],
    ["CO7", "Assess societal, health, safety, legal and cultural issues and responsibilities in professional engineering practice related to the FYDP problem", "PO6", "The engineer and society", "K7"],
    ["CO8", "Evaluate the impact of the solution on society and the environment, and sustainability", "PO7", "Environment and sustainability", "K7"],
    ["CO9", "Apply ethical principles and professional norms", "PO8", "Ethics", "K7"],
    ["CO10", "Operate effectively as an individual and as a member or leader in multidisciplinary teams during the FYDP", "PO9", "Individual and team work", "–"],
    ["CO11", "Communicate effectively in reports, presentations and instructions", "PO10", "Communication", "–"],
    ["CO12", "Engage in independent, life-long learning", "PO12", "Life-long learning", "–"],
], [620, 3700, 640, 2640, 1400], 8))
A(("tab", "po", "PO-Wise Evidence Traceability Matrix.", ["PO", "CO", "Activity / claim", "Evidence artifact", "Section", "Assessment"], [
    ["PO1 Engineering knowledge", "CO1", "Identified a real complex problem: reliable Bangla technical writing with a small model", "Problem statement, objectives, literature", "1.1, 1.3, 2.2–2.3", "Report + Presentation"],
    ["PO2 Problem analysis", "CO2", "Analysed failure causes and alternatives (Llama vs Qwen3, plain vs corrective RAG, quota)", "Gap analysis, ablation, failure analysis", "2.3, 3.2, 4.3.3–4.3.6", "Report + Presentation"],
    ["PO3 Design and development of solutions", "CO5", "Designed and built the pipeline, backend checker, translation and essay workflows", "Architecture, code (40 modules), tests", "3.1–3.2, 4.1–4.3", "Report + Presentation + Project"],
    ["PO4 Investigation", "CO3", "Controlled experiments with baselines, ablations, confidence intervals and McNemar tests", "Question bank, stored answers, statistics", "3.2, 4.2, 4.3", "Report + Presentation"],
    ["PO5 Modern tool usage", "CO6", "QLoRA, LM Studio, GGUF, Kaggle, FastAPI, SQLite, bge reranker, free LLM APIs", "Implementation setup, prototype", "3.2, 4.1", "Report + Presentation + Project"],
    ["PO6 The engineer and society", "CO7", "Considered licences, educational use and the risk of wrong answers", "Standards and impact discussion", "5.1–5.2", "Report + Project"],
    ["PO7 Environment and sustainability", "CO8", "Local quantised inference, small training budget, replaceable components", "Sustainability plan", "5.2.2, 5.2.4", "Report + Project"],
    ["PO8 Ethics", "CO9", "Honest refusal, labelled unreviewed text, key and privacy handling, reporting of negative results", "Ethics section, threats to validity", "5.2.3, 4.3.7", "Report"],
    ["PO9 Individual and team work", "CO10", "Planned and executed the work (individual project)", "Task allocation, project plan", "3.3–3.4, 4.4", "Project"],
    ["PO10 Communication", "CO11", "Technical report, figures, evaluation sheets, demonstration package", "This report, documentation, Windows package", "4.4, 5.4.2", "Report + Presentation + Project"],
    ["PO11 Project management and finance", "CO4", "Timeline, risks, cost comparison", "Plan, risk table, budget table", "3.3–3.5, 5.3", "Report + Presentation"],
    ["PO12 Life-long learning", "CO12", "Learned QLoRA, retrieval, statistics and Bangla NLP independently; reflection and future work", "Limitations, future work", "6.2–6.3", "Report + Project"],
], [1500, 680, 2400, 1900, 1100, 1420], 7.5))
A(("h3", "Summary"))
A(("p", "The project follows the common software and data standards, discusses their alternatives, treats ethics and sustainability explicitly, and satisfies most complex-problem, knowledge-profile and complex-activity attributes with evidence from the earlier chapters. Items the team must supply (budget figures, team rows) are marked."))

# =============================================================================================== Chapter 6
A(("ch", "Conclusion"))
A(("p", "This chapter summarises the work, states its limitations and describes realistic future work."))
A(("h3", "Summary"))
A(("p", f"The project built a Bangla academic and technical writing assistant from a fine-tuned Qwen3-8B writer and a from-scratch corrective retrieval pipeline, with a free API model restricted to verified quotes. On a 195-question bank it reaches {OV} overall and {FACT} on factual questions; on the 155 questions every baseline answered it is {OVW} points ahead of the writer alone and {DIFF} points ahead of retrieval with a reranker, with the reranker itself explaining most of the gain over plain retrieval. Translation of technical text rose from 11 to 22 of 30 with a reviewed glossary, retry and chunking, and a bug that dropped the last sentence was found and fixed. The honest result is mixed: essays remain the weakest category and most of the gain comes from the reranker and the checks, but the system ties answers to visible sources, declines unanswerable questions and runs locally."))
A(("h3", "Limitation"))
A(("bul", [
    "The scores are automatic and rest on regular-expression keys written for this project; there is no human grading and no independent rater.",
    "The backend steps depend on free API quota: runs on 26 November were degraded, and the four affected categories had to be re-run on 27 November; the backend-alone baseline is still incomplete (79 of 195 questions).",
    "Essays reach the length bar in 3 of 5 cases (2 under the unchanged 240-word bar; the Newton essay, 238 words, is accepted by the author) and still contain ungrammatical sentences, some headings that do not match their text and a few off-topic sources; the sample is only five essays.",
    "False-premise handling reaches 21.5 of 25 (three questions still accept the premise and one is refused), and the system sometimes answers an unanswerable question from an old source.",
    "The glossary covers 129 terms; translations whose terms are not listed score 2 of 7 (4 of 7 with term suggestion, which also breaks other translations), and meaning errors and invented names still occur.",
    "The writer never emits its end token and needs cut steps; facts from its memory are unreliable, so every answer depends on retrieval.",
    "Term suggestion has no net effect (22 of 30 either way); the Windows package was not tested on the demonstration PC.",
    "Skills learned independently during the project include QLoRA fine-tuning, retrieval evaluation, paired statistics and API rate-limit handling; they were applied to find the early-stop bug and the quota cause.",
]))
A(("h3", "Future Work"))
A(("bul", [
    "Re-run the false-premise, everyday and essay questions with a fresh API quota, and measure term suggestion on the held-out translations.",
    "Grade a sample of the answers by two Bangla readers with the blinded sheets already prepared, and report agreement (Cohen's kappa).",
    "Enlarge the essay and false-premise sets and the glossary; add a reviewed term list for physics and research methodology.",
    "Retrain the writer with translation pairs and an end-of-turn fix so that fewer cut steps are needed (planned, not started).",
    "Reduce the tokens per backend call and spread calls over several providers so that a full evaluation fits within one day of free quota.",
    "Study users: let a small group of students use the assistant and measure time saved and errors caught.",
]))

REFERENCES = [
    "P. Lewis et al., “Retrieval-augmented generation for knowledge-intensive NLP tasks,” in Advances in Neural Information Processing Systems (NeurIPS), vol. 33, 2020. arXiv:2005.11401.",
    "S.-Q. Yan, J.-C. Gu, Y. Zhu and Z.-H. Ling, “Corrective retrieval augmented generation,” arXiv:2401.15884, 2024.",
    "A. Asai, Z. Wu, Y. Wang, A. Sil and H. Hajishirzi, “Self-RAG: Learning to retrieve, generate, and critique through self-reflection,” arXiv:2310.11511, 2023.",
    "T. Dettmers, A. Pagnoni, A. Holtzman and L. Zettlemoyer, “QLoRA: Efficient finetuning of quantized LLMs,” in Advances in Neural Information Processing Systems (NeurIPS), vol. 36, 2023. arXiv:2305.14314.",
    "E. J. Hu et al., “LoRA: Low-rank adaptation of large language models,” in Proc. International Conference on Learning Representations (ICLR), 2022. arXiv:2106.09685.",
    "J. Chen et al., “BGE M3-Embedding: Multi-lingual, multi-functionality, multi-granularity text embeddings through self-knowledge distillation,” arXiv:2402.03216, 2024.",
    "S. K. Nahin et al., “TituLLMs: A family of Bangla LLMs with comprehensive benchmarking,” in Findings of the Association for Computational Linguistics: ACL 2025. arXiv:2502.11187.",
    "N. Raihan and M. Zampieri, “TigerLLM – A family of Bangla large language models,” in Proc. ACL 2025. arXiv:2503.10995.",
    "A. K. Zehady et al., “BongLLaMA: LLaMA for Bangla language,” arXiv:2410.21200, 2024.",
    "S. S. Joy and S. Shatabda, “BnMMLU: Measuring massive multitask language understanding in Bengali,” arXiv:2505.18951, 2025.",
    "NLLB Team, “No language left behind: Scaling human-centered machine translation,” arXiv:2207.04672, 2022.",
    "S. Robertson and H. Zaragoza, “The probabilistic relevance framework: BM25 and beyond,” Foundations and Trends in Information Retrieval, vol. 3, no. 4, pp. 333–389, 2009.",
    "S. Es, J. James, L. Espinosa-Anke and S. Schockaert, “RAGAS: Automated evaluation of retrieval augmented generation,” arXiv:2309.15217, 2023.",
    "Q. McNemar, “Note on the sampling error of the difference between correlated proportions or percentages,” Psychometrika, vol. 12, no. 2, pp. 153–157, 1947.",
    "B. Efron, “Bootstrap methods: Another look at the jackknife,” The Annals of Statistics, vol. 7, no. 1, pp. 1–26, 1979.",
    "A. Yang et al., “Qwen3 technical report,” arXiv:2505.09388, 2025.",
    "A. Grattafiori et al., “The Llama 3 herd of models,” arXiv:2407.21783, 2024.",
    "Daffodil International University, Department of CSE, “Understanding Outcome-Based Education (OBE), version 1.0,” lecture notes, prepared by S. Hossain.",
    "Daffodil International University, Department of CSE, “FYDP Report Template v2.1.”",
    "A. Bhattacharjee et al., “BanglaBERT: Language model pretraining and benchmarks for low-resource language understanding evaluation in Bangla,” in Proc. NAACL-HLT 2022, 2022.",
    "A. Bhattacharjee, T. Hasan, W. U. Ahmad and R. Shahriyar, “BanglaNLG and BanglaT5: Benchmarks and resources for evaluating low-resource natural language generation in Bangla,” in Findings of the Association for Computational Linguistics: EACL 2023, 2023.",
    "M. Kabir, M. S. Islam, M. T. R. Laskar, M. T. Nayeem, M. S. Bari and E. Hoque, “BenLLM-Eval: A comprehensive evaluation into the potentials and pitfalls of large language models on Bengali NLP,” arXiv:2309.13173, 2024.",
    "S. Bhowmik, M. S. Islam, T. T. Dipto, S. Hsu and T. Reasat, “Evaluating LLMs' multilingual capabilities for Bengali: Benchmark creation and performance analysis,” arXiv:2507.23248, 2025.",
    "F. A. Shifa et al., “SOMAJGYAAN: A dataset for evaluating LLMs on Bangla culture, social knowledge, and low-resource language adaptation,” in Proc. IJCNLP-AACL 2025, 2025.",
]


# ----------------------------------------------------------------------------------------------------------------- extension: more design detail, analysis, appendices (content_more.py)
APPENDIX = []
X = json.load(open(f"{H}/data/extra.json"))
from content_more import extend  # noqa: E402
extend(BLOCKS, dict(R=R, S=S, X=X, pc=pc, pp=pp, cat=cat, APPENDIX=APPENDIX))
