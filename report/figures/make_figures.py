"""Draws every figure of the report from report/data/results.json (computed by compute_results.py from the stored answers) and from the training numbers recorded in docs/STATUS.md."""
import json, os
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
H = os.path.dirname(os.path.abspath(__file__)); FIG = f"{H}/figures"
R = json.load(open(f"{H}/data/results.json"))
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.spines.top": False, "axes.spines.right": False, "axes.titlesize": 11, "axes.labelsize": 10, "figure.dpi": 150})
C = {"writer_alone": "#8c8c8c", "plain_rag": "#9ecae1", "rag_rerank": "#4292c6", "crag_plain": "#2171b5", "crag_guards": "#08519c", "full_final": "#d95f02", "gemini_alone": "#1b9e77", "backend_alone": "#1b9e77"}
LAB = {"writer_alone": "Writer alone\n(no sources)", "plain_rag": "Plain RAG\n(top-3 retrieval)", "rag_rerank": "Reranked RAG\n(+ bge reranker)", "crag_plain": "Corrective RAG\n(guards off)",
       "crag_guards": "Corrective RAG\n+ rule guards", "full_final": "Full system\n(+ backend model)", "gemini_alone": "Gemini alone\n(no sources)", "backend_alone": "Backend model alone\n(no sources)"}
S = R["systems"]

# 1. overall accuracy by system, 155 shared questions, 95% bootstrap interval
order = ["writer_alone", "plain_rag", "rag_rerank", "crag_plain", "crag_guards", "full_final", "gemini_alone"]
fig, ax = plt.subplots(figsize=(9.0, 4.4))
v = [S[k]["set155"]["mean"] * 100 for k in order]; lo = [S[k]["set155"]["ci"][0] * 100 for k in order]; hi = [S[k]["set155"]["ci"][1] * 100 for k in order]
b = ax.bar(range(len(order)), v, color=[C[k] for k in order], yerr=[np.array(v) - lo, np.array(hi) - v], capsize=4, edgecolor="white")
b[-1].set_hatch("//")
for i, x in enumerate(v): ax.text(i, hi[i] + 1.2, f"{x:.1f}%", ha="center", fontsize=9, fontweight="bold")
ax.axhline(80, color="#555", lw=0.8, ls="--"); ax.text(-0.45, 81, "80% target", ha="left", fontsize=8, color="#555")
ax.set_xticks(range(len(order))); ax.set_xticklabels([LAB[k] for k in order], fontsize=7.2); ax.set_ylim(0, 105); ax.set_ylabel("Automatic accuracy (%)")
ax.set_title("Accuracy of each system on the same 155 questions (95% bootstrap interval)")
fig.tight_layout(); fig.savefig(f"{FIG}/fig_system_comparison.png", dpi=200); plt.close(fig)

# 2. accuracy by category
cats = [("fact", "Fact\n(100)"), ("false_premise", "False premise\n(25)"), ("unanswerable", "Unanswerable\n(10)"), ("tech_paragraph", "Technical\nparagraph (15)")]
keys = ["writer_alone", "plain_rag", "rag_rerank", "crag_plain", "full_final", "gemini_alone"]
fig, ax = plt.subplots(figsize=(8.6, 4.3)); w = 0.14
for j, k in enumerate(keys):
    ys = [S[k]["by_cat"][c]["sum"] / S[k]["by_cat"][c]["n"] * 100 if S[k]["by_cat"][c]["n"] else 0 for c, _ in cats]
    ax.bar(np.arange(len(cats)) + (j - 2.5) * w, ys, w, color=C[k], label=LAB[k].replace("\n", " "), hatch="//" if k == "gemini_alone" else None, edgecolor="white")
ax.set_xticks(range(len(cats))); ax.set_xticklabels([l for _, l in cats]); ax.set_ylim(0, 126); ax.set_yticks([0, 20, 40, 60, 80, 100]); ax.set_ylabel("Automatic accuracy (%)")
ax.legend(fontsize=7, ncol=3, loc="upper center", frameon=False, bbox_to_anchor=(0.5, 1.02)); ax.set_title("Accuracy by question category", pad=22)
fig.tight_layout(); fig.savefig(f"{FIG}/fig_category_accuracy.png", dpi=200); plt.close(fig)

# 3. paired differences (forest plot)
P = [p for p in R["paired"] if (p["a"], p["b"]) in [("rag_rerank", "plain_rag"), ("crag_plain", "rag_rerank"), ("full_final", "rag_rerank"), ("full_final", "crag_plain"), ("full_final", "gemini_alone")]]
NAMES = {("rag_rerank", "plain_rag"): "Reranked RAG minus plain RAG", ("crag_plain", "rag_rerank"): "Corrective RAG minus reranked RAG", ("full_final", "rag_rerank"): "Full system minus reranked RAG",
         ("full_final", "crag_plain"): "Full system minus corrective RAG", ("full_final", "gemini_alone"): "Full system minus Gemini alone", ("full_final", "backend_alone"): "Full system minus backend model alone"}
fig, ax = plt.subplots(figsize=(7.6, 3.4))
for i, p in enumerate(P[::-1]):
    sig = p["lo"] > 0 or p["hi"] < 0
    ax.errorbar(p["diff"] * 100, i, xerr=[[(p["diff"] - p["lo"]) * 100], [(p["hi"] - p["diff"]) * 100]], fmt="o", color="#d95f02" if sig else "#777", capsize=4)
    ax.text(p["hi"] * 100 + 2, i, f"{p['diff']*100:+.1f}  (p={p['p']:.3f})" if p["p"] >= 0.001 else f"{p['diff']*100:+.1f}  (p<0.001)", va="center", fontsize=8)
ax.axvline(0, color="#333", lw=0.8); ax.set_yticks(range(len(P))); ax.set_yticklabels([NAMES[(p["a"], p["b"])] for p in P[::-1]], fontsize=8.5)
ax.set_xlabel("Difference in accuracy (percentage points, paired, 95% interval)"); ax.set_xlim(-20, 58); ax.set_title("Paired differences between systems (150 questions)")
fig.tight_layout(); fig.savefig(f"{FIG}/fig_paired_differences.png", dpi=200); plt.close(fig)

# 4. ablation
A = R["ablation"]; names = {"paragraph": "Paragraph route (technical\nparagraph from sources)", "techwrite": "Technical-write route", "outline": "Outline step (essays)", "correction": "Verified correction\n(false premise)",
                          "premise": "Ordinal premise check", "searchhelp": "Search help", "yearcheck": "Year check", "writer_refused": "Writer-refused guard", "dangling": "Dangling-pronoun guard", "glitch": "Glitch retry", "cites": "Citation cleanup", "review": "Paragraph reviewer"}
ks = sorted(A, key=lambda g: A[g]["diff"]); fig, ax = plt.subplots(figsize=(7.8, 4.6))
ax.barh(range(len(ks)), [A[g]["diff"] * 100 for g in ks], color=["#d95f02" if A[g]["diff"] > 0.05 else "#9ecae1" for g in ks])
for i, g in enumerate(ks): ax.text(A[g]["diff"] * 100 + 1, i, f"{A[g]['diff']*100:+.1f}  (n={A[g]['n']})", va="center", fontsize=8)
ax.set_yticks(range(len(ks))); ax.set_yticklabels([names.get(g, g) for g in ks], fontsize=8); ax.set_xlim(0, 100)
ax.set_xlabel("Accuracy lost when the step is switched off (percentage points)"); ax.set_title("Contribution of each step (ablation)")
fig.tight_layout(); fig.savefig(f"{FIG}/fig_ablation.png", dpi=200); plt.close(fig)

# 5. translation progress
T = R["translation"]; fig, ax = plt.subplots(figsize=(6.8, 3.8)); labs = ["Everything off", "Rule-based steps\n(glossary, retry, chunks)", "Rules + backend\nmeaning check"]
before = [T["off_before"]["ok"], T["rules_before"]["ok"], None]; after = [T["off_after"]["ok"], T["rules_after"]["ok"], T["rules_backend_after"]["ok"]]
x = np.arange(3)
ax.bar(x[:2] - 0.19, before[:2], 0.36, color="#bdbdbd", label="before the early-stop fix"); ax.bar(x - (-0.19 if False else 0.0) + (0.19 if True else 0), after, 0.36, color="#d95f02", label="after the fix")
ax.bar(x[:2] + 0.19 - 0.19, [0, 0], 0)  # keep axes tidy
for i, a in enumerate(after): ax.text(i + 0.19, a + 0.5, f"{int(a)}/30", ha="center", fontsize=9, fontweight="bold")
for i, bv in enumerate(before[:2]): ax.text(i - 0.19, bv + 0.5, f"{int(bv)}/30", ha="center", fontsize=9, color="#555")
ax.set_xticks(x); ax.set_xticklabels(labs, fontsize=8.5); ax.set_ylim(0, 33); ax.set_ylabel("Translations judged correct (of 30)"); ax.legend(frameon=False, fontsize=8, loc="upper left"); ax.set_title("Translation: what each step added")
fig.tight_layout(); fig.savefig(f"{FIG}/fig_translation.png", dpi=200); plt.close(fig)

# 6. latency
L = R["latency"]; ks = ["everyday", "fact", "false_premise", "tech_paragraph", "unanswerable", "translation", "long_essay"]; nm = {"everyday": "Everyday", "fact": "Fact", "false_premise": "False premise", "tech_paragraph": "Technical\nparagraph", "unanswerable": "Unanswerable", "translation": "Translation", "long_essay": "Essay"}
fig, ax = plt.subplots(figsize=(7.6, 3.8)); ax.bar(range(len(ks)), [L[k]["mean"] for k in ks], color="#4292c6")
ax.scatter(range(len(ks)), [L[k]["median"] for k in ks], color="#d95f02", zorder=3, label="median", s=28)
for i, k in enumerate(ks): ax.text(i, L[k]["mean"] + 6, f"{L[k]['mean']:.0f}s", ha="center", fontsize=8)
ax.set_xticks(range(len(ks))); ax.set_xticklabels([nm[k] for k in ks], fontsize=8); ax.set_ylabel("Seconds per answer (mean)"); ax.legend(frameon=False, fontsize=8)
ax.set_title("Time per answer, full system (RTX 4060 8 GB, writer in LM Studio)"); fig.tight_layout(); fig.savefig(f"{FIG}/fig_latency.png", dpi=200); plt.close(fig)

# 7. training: Stage 1 bits per character and MCQ, Stage 2 eval loss (numbers from docs/STATUS.md, read from the Kaggle runs)
fig, axs = plt.subplots(1, 3, figsize=(10.4, 3.5), gridspec_kw={"width_ratios": [1.2, 1.2, 1]})
m = ["Llama-3.1-8B\nbase", "Llama\nStage 1", "Qwen3-8B\nbase", "Qwen3\nStage 1"]; col = ["#9ecae1", "#9ecae1", "#fdae6b", "#d95f02"]
axs[0].bar(range(4), [1.288, 1.387, 1.268, 1.190], color=col); axs[0].set_ylim(1.1, 1.42); axs[0].set_xticks(range(4)); axs[0].set_xticklabels(m, fontsize=7.5); axs[0].set_title("(a) Bits per character\n(lower is better)")
for i, t in enumerate([1.288, 1.387, 1.268, 1.190]): axs[0].text(i, t + 0.006, f"{t:.3f}", ha="center", fontsize=8)
axs[1].bar(range(4), [45.6, 39.6, 55.5, 55.0], color=col); axs[1].set_ylim(30, 62); axs[1].set_xticks(range(4)); axs[1].set_xticklabels(m, fontsize=7.5); axs[1].set_title("(b) Multiple-choice accuracy (%)\n1,050 questions")
for i, t in enumerate([45.6, 39.6, 55.5, 55.0]): axs[1].text(i, t + 0.6, f"{t:.1f}", ha="center", fontsize=8)
axs[2].plot([1, 2, 3], [0.1418, 0.1209, 0.1206], "o-", color="#d95f02"); axs[2].set_xticks([1, 2, 3]); axs[2].set_xlabel("Epoch"); axs[2].set_ylabel("Evaluation loss"); axs[2].set_title("(c) Stage 2 evaluation loss")
for e, t in zip([1, 2, 3], [0.1418, 0.1209, 0.1206]): axs[2].text(e + 0.08, t + 0.003, f"{t:.4f}", ha="left", fontsize=8)
axs[2].set_ylim(0.11, 0.15); axs[2].set_xlim(0.7, 3.7)
fig.tight_layout(); fig.savefig(f"{FIG}/fig_training.png", dpi=200); plt.close(fig)
print("figures:", sorted(os.listdir(FIG)))

# ---------------------------------------------------------------------------------------------------------------- extra figures for the longer report
X = json.load(open(f"{H}/data/extra.json"))
# 8. failure taxonomy of the final run (stacked: correct and the failure kinds)
order_c = ["fact", "false_premise", "unanswerable", "tech_paragraph", "translation", "everyday", "long_essay"]
nm = {"fact": "Fact", "false_premise": "False premise", "unanswerable": "Unanswerable", "tech_paragraph": "Technical\nparagraph", "translation": "Translation", "everyday": "Everyday", "long_essay": "Essay"}
tax = X["taxonomy"]; n_of = {c: sum(tax[c].values()) for c in order_c}
kinds = ["correct", "answered but key not matched", "refused although the topic exists", "refused (half credit)", "premise accepted or no correction", "answered instead of declining", "required term missing", "English word left", "required term missing + English word left", "shorter than 240 words", "too short or foreign script", "too short or junk"]
palette = {"correct": "#4daf4a", "answered but key not matched": "#e41a1c", "refused although the topic exists": "#ff7f00", "refused (half credit)": "#fdbf6f", "premise accepted or no correction": "#e41a1c", "answered instead of declining": "#e41a1c",
           "required term missing": "#984ea3", "English word left": "#cab2d6", "required term missing + English word left": "#6a3d9a", "shorter than 240 words": "#a6761d", "too short or foreign script": "#999999", "too short or junk": "#999999"}
fig, ax = plt.subplots(figsize=(8.4, 4.2)); left = np.zeros(len(order_c))
for k in kinds:
    vals = np.array([tax[c].get(k, 0) / n_of[c] * 100 for c in order_c])
    if vals.sum() == 0: continue
    ax.barh(range(len(order_c)), vals, left=left, color=palette[k], edgecolor="white", label=k)
    for i, v in enumerate(vals):
        if v >= 7: ax.text(left[i] + v / 2, i, f"{tax[order_c[i]].get(k, 0)}", ha="center", va="center", fontsize=8, color="white" if k != "refused (half credit)" else "black")
    left += vals
ax.set_yticks(range(len(order_c))); ax.set_yticklabels([f"{nm[c]} ({n_of[c]})" for c in order_c], fontsize=8.5); ax.invert_yaxis(); ax.set_xlim(0, 100); ax.set_xlabel("Share of the category (%); numbers are answer counts")
ax.legend(fontsize=6.6, ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.17), frameon=False); ax.set_title("What happened to each answer in the final run")
fig.tight_layout(); fig.savefig(f"{FIG}/fig_error_breakdown.png", dpi=200); plt.close(fig)

# 9. backend availability per run
runs = [("run1", "Run 1\n(180)"), ("final", "Run of 26 Nov\n(195)"), ("fix2", "Re-run 2\n(40)"), ("fix3", "Re-run 3\n(29)"), ("fix4", "Re-run 4\n(19, stopped)"), ("clean", "Clean re-run\n27 Nov (70)")]
fig, ax = plt.subplots(figsize=(7.8, 3.8)); w = 0.26
for j, (k, lab_, col) in enumerate([("evidence_failed", "evidence step failed", "#e41a1c"), ("review_failed", "reviewer failed", "#ff7f00"), ("outline_failed", "outline failed", "#984ea3")]):
    ax.bar(np.arange(len(runs)) + (j - 1) * w, [X["runs"][r][k] / X["runs"][r]["n"] * 100 for r, _ in runs], w, color=col, label=lab_)
ax.set_xticks(range(len(runs))); ax.set_xticklabels([l for _, l in runs], fontsize=8.5); ax.set_ylabel("Answers with a failed backend step (%)"); ax.set_ylim(0, 100)
ax2 = ax.twinx(); ax2.plot(range(len(runs)), [X["runs"][r]["mean"] * 100 for r, _ in runs], "ko-", label="mean accuracy of the answers in the run"); ax2.set_ylim(0, 100); ax2.set_ylabel("Mean automatic accuracy (%)"); ax2.spines["right"].set_visible(True)
h1, l1 = ax.get_legend_handles_labels(); h2, l2 = ax2.get_legend_handles_labels(); ax.legend(h1 + h2, l1 + l2, fontsize=7.5, loc="upper left", frameon=False)
ax.set_title("Backend availability in each run (re-runs cover only the degraded categories)"); fig.tight_layout(); fig.savefig(f"{FIG}/fig_availability.png", dpi=200); plt.close(fig)
print("extra figures done")


# 10. schedule (approximate, from the repository history)
import datetime as dt
tasks = [("Problem, literature, data collection", "2026-06-18", "2026-09-30"), ("Corpus, decontamination, tokenizer study", "2026-10-01", "2026-10-31"), ("Stage 1 and 2 training (Llama, then Qwen3)", "2026-10-15", "2026-11-25"),
         ("Retrieval pipeline, grader, web fallback", "2026-11-01", "2026-11-20"), ("Backend model, translation, essays", "2026-11-18", "2026-11-26"), ("Evaluation harness, experiments, ablations", "2026-11-20", "2026-11-26"),
         ("Windows packaging", "2026-11-24", "2026-11-26"), ("Final report", "2026-11-26", "2026-12-10")]
fig, ax = plt.subplots(figsize=(8.4, 3.6))
d0 = dt.date(2026, 6, 1)
for i, (n_, a_, b_) in enumerate(tasks):
    x0 = (dt.date.fromisoformat(a_) - d0).days; x1 = (dt.date.fromisoformat(b_) - d0).days
    ax.barh(i, max(x1 - x0, 2), left=x0, color="#4292c6" if i < len(tasks) - 1 else "#d95f02", edgecolor="white")
ax.set_yticks(range(len(tasks))); ax.set_yticklabels([t[0] for t in tasks], fontsize=8); ax.invert_yaxis()
ticks = [dt.date(2026, m, 1) for m in range(6, 13)]; ax.set_xticks([(t - d0).days for t in ticks]); ax.set_xticklabels([t.strftime("%b") for t in ticks], fontsize=8)
ax.set_xlabel("2026 (approximate; dates from the repository history)"); ax.set_title("Project schedule")
fig.tight_layout(); fig.savefig(f"{FIG}/fig_gantt.png", dpi=200); plt.close(fig)
print("gantt done")
