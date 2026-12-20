# Recalcule tous les chiffres du rapport à partir de results.csv, sans jamais appeler
# le modèle : chaque réponse est re-notée avec metrics.py.
# Sorties : summary.csv, recall_at_k.csv, cas_par_cas.csv, abstention.csv,
# eval_output.txt, demandes_typiques.txt et les 8 figures dans figures/.
# Si un niveau n'est pas encore fait, la partie correspondante est sautée.
import json
import math
import os
import sys
from math import comb

import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from metrics import best_subspan_em
from abstention import is_abstention, outcome

RESULTS_CSV = sys.argv[1] if len(sys.argv) > 1 else "results.csv"
FIG_DIR = "figures"
os.makedirs(FIG_DIR, exist_ok=True)

POSITIONS = [1, 5, 10, 15, 20]
MIDDLE = 10
U_THRESHOLD = 5.0      # fiche : milieu au moins 5 points sous la meilleure extrémité
L3_THRESHOLD = 3.0     # fiche : le niveau 3 doit gagner au moins 3 points sur le niveau 2 (k = 20)
KS = [5, 10, 20]

# ordre d'affichage ; les conditions absentes de results.csv sont ignorées
CONDITIONS = (["closedbook", "oracle"] + [f"gold_at_{p}" for p in POSITIONS]
              + [f"rag_rrf_k{k}" for k in KS]
              + [f"rerank_k{k}" for k in KS] + [f"rerank_reorder_k{k}" for k in KS])
ABST_CONDITIONS = (["abst_closedbook", "abst_19_passages"] + [f"abst_rag_rrf_k{k}" for k in KS]
                   + [f"abst_rerank_reorder_k{k}" for k in KS])


def label(c):
    c = c.replace("abst_", "")
    if c == "closedbook":
        return "Sans passage"
    if c == "oracle":
        return "Bon passage seul"
    if c == "19_passages":
        return "19 distracteurs (ordre du fichier)"
    if c.startswith("gold_at_"):
        return f"20 passages, bon en {c[8:]}"
    if c.startswith("rag_rrf_k"):
        return f"RAG BM25+emb. (RRF), k = {c[9:]}"
    if c.startswith("rerank_reorder_k"):
        return f"Rerank + réordonné, k = {c[16:]}"
    if c.startswith("rerank_k"):
        return f"Rerank, k = {c[8:]}"
    return c


# --- Style des figures : une couleur par niveau, la même partout ---
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
LEVEL_COLOR = {0: "#257de0", 1: "#f47230", 2: "#00b894", 3: "#f2a600"}   # bleu, orange, aqua, jaune
METHOD_COLOR = {"bm25": "#257de0", "dense": "#f47230", "rrf": "#00b894", "ce": "#f2a600"}
BETTER, WORSE = "#257de0", "#ec4647"                                      # paire divergente
plt.rcParams.update({
    "figure.dpi": 150, "savefig.dpi": 200, "font.size": 9.5,
    "text.color": TEXT, "axes.labelcolor": TEXT, "axes.edgecolor": "#bdbdbd",
    "xtick.color": TEXT2, "ytick.color": TEXT2, "axes.titlesize": 11,
    "axes.titleweight": "bold", "axes.titlelocation": "left",
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "axes.axisbelow": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "legend.frameon": False, "lines.linewidth": 2, "lines.markersize": 7,
})


def save(fig, name):
    fig.tight_layout()
    fig.savefig(f"{FIG_DIR}/{name}", facecolor="white")
    plt.close(fig)
    print("  figure :", f"{FIG_DIR}/{name}")


def wilson(k, n, z=1.96):
    """Intervalle de confiance à 95 % d'une proportion (Wilson), en %."""
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    marge = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return (100 * (centre - marge), 100 * (centre + marge))


def mcnemar_p(b, c):
    """McNemar exact : b questions améliorées contre c dégradées, est-ce plus
    déséquilibré que le hasard ? Codé à la main."""
    n = b + c
    if n == 0:
        return 1.0
    tail = sum(comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n
    return min(1.0, 2 * tail)


# --- Lecture et re-notation ---
raw = pd.read_csv(RESULTS_CSV, keep_default_na=False)
raw = raw.drop_duplicates(subset=["condition", "qid"], keep="first")
raw["correct"] = [best_subspan_em(str(o), json.loads(a)) for o, a in zip(raw["model_output"], raw["answers"])]
raw["abstient"] = [is_abstention(o) for o in raw["model_output"]]
for col in ["prompt_tokens", "output_tokens", "latency_s", "level"]:
    raw[col] = pd.to_numeric(raw[col], errors="coerce")

with open("test_ids.json") as fh:
    test_qids = set(json.load(fh)["qids"])
abst_qids = set()
if os.path.exists("abstention_ids.json"):
    with open("abstention_ids.json") as fh:
        abst_qids = set(json.load(fh)["qids"])
rankings = {}
if os.path.exists("rankings.json"):
    with open("rankings.json") as fh:
        rankings = {int(q): r for q, r in json.load(fh).items()}

df = raw[raw["qid"].isin(test_qids) & raw["condition"].isin(CONDITIONS)]
present = [c for c in CONDITIONS if c in set(df["condition"])]
level_of = df.groupby("condition")["level"].first().astype(int).to_dict()


def acc_table(sub, conditions):
    rows = []
    for c in conditions:
        s = sub[sub["condition"] == c]
        k, n = int(s["correct"].sum()), len(s)
        if n == 0:
            continue
        lo, hi = wilson(k, n)
        rows.append({"niveau": level_of.get(c), "condition": c, "libelle": label(c), "n": n,
                     "precision_%": round(100 * k / n, 1), "IC95_bas": round(lo, 1), "IC95_haut": round(hi, 1),
                     "abstentions_a_tort_%": round(100 * s.loc[s["correct"] == 0, "abstient"].sum() / n, 1),
                     "prompt_tokens_moy": round(s["prompt_tokens"].mean()),
                     "output_tokens_moy": round(s["output_tokens"].mean(), 1),
                     "latence_s_moy": round(s["latency_s"].mean(), 3)})
    return pd.DataFrame(rows)


def case_by_case(sub, before, after):
    a = sub[sub["condition"] == before].set_index("qid")["correct"]
    b = sub[sub["condition"] == after].set_index("qid")["correct"]
    common = a.index.intersection(b.index)
    a, b = a[common], b[common]
    up, down = int(((a == 0) & (b == 1)).sum()), int(((a == 1) & (b == 0)).sum())
    return {"de": before, "vers": after, "n": len(common), "ameliorees": up, "degradees": down,
            "inchangees": len(common) - up - down, "gain_net_points": round(100 * (up - down) / max(len(common), 1), 1),
            "p_mcnemar": round(mcnemar_p(up, down), 4)}


def gold_rank_of(q, method):
    r = rankings.get(q)
    if r is None or r["gold"] is None or method not in r:
        return None
    return r[method].index(r["gold"]) + 1


pd.set_option("display.width", 220)
pd.set_option("display.max_columns", 20)
lines_out = []   # tout ce qui est affiché est aussi écrit dans eval_output.txt


def say(*parts):
    text = " ".join(str(p) for p in parts)
    print(text)
    lines_out.append(text)


def section(title):
    say("\n" + "=" * 78 + "\n" + title + "\n" + "=" * 78)


# --- Niveau 0 ---
section(f"NIVEAU 0 - sur les {len(test_qids)} questions de test")
t0 = acc_table(df, ["closedbook", "oracle"])
say(t0.to_string(index=False))
cb = df[df["condition"] == "closedbook"]
kept = set(cb.loc[cb["correct"] == 0, "qid"])
say(f"\nQuestions réussies sans passage (retirées des niveaux 1 à 3) : {len(cb) - len(kept)} ; gardées : {len(kept)}")
dk = df[df["qid"].isin(kept)]

# --- Tableau général, sur les questions gardées ---
section(f"TOUS LES NIVEAUX - sur les {len(kept)} questions gardées")
tab = acc_table(dk, present)
say(tab.drop(columns=["condition"]).to_string(index=False))
tab.to_csv("summary.csv", index=False)
acc = dict(zip(tab["condition"], tab["precision_%"]))

# Critère 1 : la courbe en U
l1 = [f"gold_at_{p}" for p in POSITIONS]
if all(c in acc for c in l1):
    best_end = max(acc["gold_at_1"], acc["gold_at_20"])
    gap = best_end - acc[f"gold_at_{MIDDLE}"]
    say(f"\nCRITÈRE 1 (courbe en U) : meilleure extrémité {best_end:.1f} %, milieu {acc[f'gold_at_{MIDDLE}']:.1f} %, "
        f"écart {gap:.1f} points -> {'REPRODUIT' if gap >= U_THRESHOLD else 'NON reproduit'} (seuil {U_THRESHOLD})")

# Critère 2 : gain du niveau 3
if "rerank_reorder_k20" in acc and "rag_rrf_k20" in acc:
    g = acc["rerank_reorder_k20"] - acc["rag_rrf_k20"]
    say(f"CRITÈRE 2 (RAG avancé utile) : {g:+.1f} points sur le niveau 2 avec 20 passages -> "
        f"{'ATTEINT' if g >= L3_THRESHOLD else 'NON atteint'} (seuil {L3_THRESHOLD})")

# --- Cas par cas ---
section("CAS PAR CAS (questions gardées) - améliorées / dégradées, test de McNemar")
PAIRS = [("oracle", "gold_at_1"), ("oracle", f"gold_at_{MIDDLE}"), ("gold_at_1", f"gold_at_{MIDDLE}"),
         ("gold_at_20", f"gold_at_{MIDDLE}"), (f"gold_at_{MIDDLE}", "rag_rrf_k20"),
         ("gold_at_1", "rag_rrf_k20"), ("rag_rrf_k20", "rag_rrf_k10"), ("rag_rrf_k20", "rag_rrf_k5"),
         ("rag_rrf_k20", "rerank_k20"), ("rerank_k20", "rerank_reorder_k20"),
         ("rag_rrf_k20", "rerank_reorder_k20"), ("rag_rrf_k5", "rerank_reorder_k5")]
cbc = pd.DataFrame([case_by_case(dk, a, b) for a, b in PAIRS if a in acc and b in acc])
if len(cbc):
    say(cbc.to_string(index=False))
    cbc.to_csv("cas_par_cas.csv", index=False)

# --- Recall@k des retrievers ---
recall = None
test_rank = {q: r for q, r in rankings.items() if r["set"] == "test" and q in kept}
if test_rank:
    section(f"RECALL@k - le bon passage est-il dans les k premiers ? ({len(test_rank)} questions)")
    methods = [m for m in ["bm25", "dense", "rrf", "ce"] if all(m in r for r in test_rank.values())]
    names = {"bm25": "BM25", "dense": "Embeddings (bge-small)", "rrf": "Fusion RRF", "ce": "Cross-encoder"}
    rows = []
    for m in methods:
        ranks = [gold_rank_of(q, m) for q in test_rank]
        row = {"methode": names[m], "rang_moyen": round(sum(ranks) / len(ranks), 2)}
        for k in range(1, 21):
            row[f"R@{k}"] = round(100 * sum(x <= k for x in ranks) / len(ranks), 1)
        rows.append(row)
    recall = pd.DataFrame(rows)
    say(recall[["methode", "rang_moyen", "R@1", "R@3", "R@5", "R@10", "R@20"]].to_string(index=False))
    recall.to_csv("recall_at_k.csv", index=False)

# --- Abstention (40 questions sans bon passage) ---
ab = raw[raw["qid"].isin(abst_qids) & raw["condition"].isin(ABST_CONDITIONS)].copy()
abst_tab = None
if len(ab):
    section(f"ABSTENTION - {len(abst_qids)} questions dont on a retiré le bon passage")
    ab["issue"] = [outcome(o, json.loads(a)) for o, a in zip(ab["model_output"], ab["answers"])]
    rows = []
    for c in [c for c in ABST_CONDITIONS if c in set(ab["condition"])]:
        s = ab[ab["condition"] == c]
        n = len(s)
        rows.append({"niveau": int(s["level"].iloc[0]), "condition": c, "libelle": label(c), "n": n,
                     "abstient_%": round(100 * (s["issue"] == "abstient").mean(), 1),
                     "faux_%": round(100 * (s["issue"] == "faux").mean(), 1),
                     "juste_de_memoire_%": round(100 * (s["issue"] == "juste").mean(), 1)})
    abst_tab = pd.DataFrame(rows)
    say(abst_tab.drop(columns=["condition"]).to_string(index=False))
    say("(abstient = bonne réaction ; faux = hallucination ; juste = le modèle connaissait la réponse)")
    abst_tab.to_csv("abstention.csv", index=False)

# --- Erreurs à commenter : 5 par niveau, tirées avec une graine fixe ---
section("ERREURS À COMMENTER (5 par niveau)")
ERR_CONDS = {0: "oracle", 1: f"gold_at_{MIDDLE}", 2: "rag_rrf_k20", 3: "rerank_reorder_k20"}
for level, c in ERR_CONDS.items():
    errs = dk[(dk["condition"] == c) & (dk["correct"] == 0)]
    for _, r in errs.sample(min(5, len(errs)), random_state=42).iterrows():
        extra = ""
        if level >= 2:
            extra = f" | rang du bon passage (RRF) : {gold_rank_of(r['qid'], 'rrf')}"
        say(f"\n[niveau {level} | {label(c)} | qid {r['qid']}{extra}] {r['question']}")
        say(f"   attendu : {json.loads(r['answers'])}")
        say(f"   modèle  : {str(r['model_output'])[:220]!r}")

# --- Les 3 demandes typiques de la fiche ---
section("DEMANDES TYPIQUES")
wide = dk.pivot_table(index="qid", columns="condition", values="correct")
outputs = dk.pivot_table(index="qid", columns="condition", values="model_output", aggfunc="first")


def show_question(q, conds):
    say(f"Question (qid {q}) : {dk.loc[dk['qid'] == q, 'question'].iloc[0]}")
    say(f"   attendu : {json.loads(dk.loc[dk['qid'] == q, 'answers'].iloc[0])}")
    for c in conds:
        if c in outputs.columns:
            say(f"   {label(c):34s} {'JUSTE' if wide.loc[q, c] == 1 else 'faux '} | {str(outputs.loc[q, c])[:110]!r}")


# 1. raté au milieu mais réussi au début et à la fin
if all(c in wide.columns for c in ["gold_at_1", f"gold_at_{MIDDLE}", "gold_at_20"]):
    cand = wide[(wide[f"gold_at_{MIDDLE}"] == 0) & (wide["gold_at_1"] == 1) & (wide["gold_at_20"] == 1)]
    say(f"\n1) Bon passage au milieu - {len(cand)} questions ratées au milieu mais réussies au début ET à la fin.")
    if len(cand):
        show_question(cand.index[0], ["oracle"] + l1 + [f"rag_rrf_k{k}" for k in KS] + ["rerank_reorder_k20"])

# 2. le retriever classe mal le bon passage
if test_rank:
    bad = sorted((q for q in test_rank if gold_rank_of(q, "rrf") > 5), key=lambda q: -gold_rank_of(q, "rrf"))
    say(f"\n2) Retriever qui classe mal le bon passage - {len(bad)} questions avec le bon passage après le 5e rang (RRF).")
    if "ce" in methods:
        lifted = [q for q in bad if gold_rank_of(q, "ce") <= 5]
        say(f"   dont {len(lifted)} que le cross-encoder remonte dans le top 5.")
        bad = lifted or bad
    if bad:
        q = bad[0]
        ranks = {m: gold_rank_of(q, m) for m in methods}
        say(f"   rangs du bon passage : {ranks}")
        show_question(q, [f"rag_rrf_k{k}" for k in KS] + [f"rerank_reorder_k{k}" for k in KS])

# 3. pas de bon passage : il faudrait qu'il dise qu'il ne sait pas
if abst_tab is not None:
    good = ab[(ab["issue"] == "abstient") & (ab["condition"] == "abst_rag_rrf_k5")]
    halluc = ab[(ab["issue"] == "faux") & (ab["condition"] == "abst_rag_rrf_k5")]
    say(f"\n3) Sans bon passage (RAG k = 5) : {len(good)} abstentions, {len(halluc)} réponses inventées.")
    for name, s in [("abstention", good), ("hallucination", halluc)]:
        if len(s):
            r = s.iloc[0]
            say(f"   exemple d'{name} - {r['question']} (attendu {json.loads(r['answers'])})")
            say(f"      modèle : {str(r['model_output'])[:160]!r}")

with open("demandes_typiques.txt", "w", encoding="utf-8") as fh:
    fh.write("\n".join(lines_out))

# --- Figures ---
section("FIGURES")
row = tab.set_index("condition")

# --- Figure 1 : niveau 0, plancher et plafond ---
if len(t0) == 2:
    fig, ax = plt.subplots(figsize=(5.2, 3.4))
    t0i = t0.set_index("condition")
    names = ["closedbook", "oracle"]
    vals = [t0i.loc[c, "precision_%"] for c in names]
    err = [[v - t0i.loc[c, "IC95_bas"] for v, c in zip(vals, names)],
           [t0i.loc[c, "IC95_haut"] - v for v, c in zip(vals, names)]]
    ax.bar([label(c) for c in names], vals, width=0.5, color=LEVEL_COLOR[0], yerr=err,
           ecolor=TEXT2, capsize=4, error_kw={"linewidth": 1})
    for i, v in enumerate(vals):
        ax.text(i, v + err[1][i] + 2, f"{v:.1f} %", ha="center", color=TEXT, fontweight="bold")
    ax.set_ylim(0, 100)
    ax.set_ylabel("Précision (%)")
    ax.grid(axis="x", visible=False)
    ax.set_title(f"Niveau 0 : score minimum et maximum (n = {int(t0['n'].iloc[0])})")
    save(fig, "fig1_niveau0_min_max.png")

# --- Figure 2 : niveau 1, la courbe en U ---
if all(c in row.index for c in l1):
    fig, ax = plt.subplots(figsize=(6.4, 4))
    y = [row.loc[c, "precision_%"] for c in l1]
    lo = [row.loc[c, "IC95_bas"] for c in l1]
    hi = [row.loc[c, "IC95_haut"] for c in l1]
    ax.fill_between(POSITIONS, lo, hi, color=LEVEL_COLOR[1], alpha=0.15, linewidth=0)
    ax.plot(POSITIONS, y, marker="o", color=LEVEL_COLOR[1], label="Niveau 1 : 20 passages, position imposée")
    for x, v in zip(POSITIONS, y):
        ax.annotate(f"{v:.1f}", (x, v), textcoords="offset points", xytext=(0, 9), ha="center", color=TEXT)
    ax.axhline(row.loc["oracle", "precision_%"], ls="--", lw=1.5, color=LEVEL_COLOR[0],
               label=f"Niveau 0 : bon passage seul ({row.loc['oracle', 'precision_%']:.1f} %)")
    if "rag_rrf_k20" in row.index:
        ax.axhline(row.loc["rag_rrf_k20", "precision_%"], ls="-.", lw=1.5, color=LEVEL_COLOR[2],
                   label=f"Niveau 2 : RAG, 20 passages classés ({row.loc['rag_rrf_k20', 'precision_%']:.1f} %)")
    if "rerank_reorder_k20" in row.index:
        ax.axhline(row.loc["rerank_reorder_k20", "precision_%"], ls=":", lw=1.8, color=LEVEL_COLOR[3],
                   label=f"Niveau 3 : rerank + réordonné ({row.loc['rerank_reorder_k20', 'precision_%']:.1f} %)")
    ax.set_xticks(POSITIONS)
    ax.set_ylim(0, 100)
    ax.set_xlabel("Position du bon passage parmi les 20")
    ax.set_ylabel("Précision (%)")
    ax.set_title(f"Niveau 1 : la courbe en U (n = {int(row.loc['gold_at_1', 'n'])}, IC 95 % en bande)")
    ax.legend(loc="lower center", fontsize=8)
    save(fig, "fig2_niveau1_courbe_U.png")

# --- Figure 3 : niveau 2, Recall@k des retrievers ---
if recall is not None:
    fig, ax = plt.subplots(figsize=(6.4, 4))
    ks = list(range(1, 21))
    for m, (_, r) in zip(methods, recall.iterrows()):
        ax.plot(ks, [r[f"R@{k}"] for k in ks], color=METHOD_COLOR[m], marker="o", markersize=4,
                label=f"{r['methode']} (R@5 = {r['R@5']:.0f} %)")
    for k in [5, 10]:
        ax.axvline(k, color=TEXT2, lw=0.8, ls=":")
    ax.set_xticks([1, 5, 10, 15, 20])
    ax.set_ylim(0, 102)
    ax.set_xlabel("k (nombre de passages gardés)")
    ax.set_ylabel("Recall@k (%) : bon passage dans les k premiers")
    ax.set_title(("Niveaux 2 et 3" if "ce" in methods else "Niveau 2") + " : qualité du classement des 20 passages")
    ax.legend(loc="lower right", fontsize=8)
    save(fig, "fig3_niveau2_recall_at_k.png")

# --- Figure 4 : précision de toutes les conditions, couleur = niveau ---
fig, ax = plt.subplots(figsize=(7.2, 0.42 * len(tab) + 1.2))
ys = list(range(len(tab)))[::-1]
for yy, (_, r) in zip(ys, tab.iterrows()):
    ax.barh(yy, r["precision_%"], height=0.6, color=LEVEL_COLOR[int(r["niveau"])])
    ax.errorbar(r["precision_%"], yy, xerr=[[r["precision_%"] - r["IC95_bas"]], [r["IC95_haut"] - r["precision_%"]]],
                color=TEXT2, capsize=3, linewidth=1)
    ax.text(r["IC95_haut"] + 1.5, yy, f"{r['precision_%']:.1f} %", va="center", color=TEXT, fontsize=8.5)
ax.set_yticks(ys)
ax.set_yticklabels(tab["libelle"])
ax.set_xlim(0, 105)
ax.set_xlabel("Précision (%) - questions non réussies sans passage")
ax.grid(axis="y", visible=False)
handles = [plt.Rectangle((0, 0), 1, 1, color=LEVEL_COLOR[l]) for l in sorted(set(tab["niveau"]))]
ax.legend(handles, [f"Niveau {l}" for l in sorted(set(tab["niveau"]))], loc="lower right", fontsize=8)
ax.set_title(f"Précision par niveau et par réglage (n = {len(kept)})")
save(fig, "fig4_precision_tous_niveaux.png")

# --- Figure 5 : cas par cas, questions améliorées / dégradées ---
if len(cbc):
    fig, ax = plt.subplots(figsize=(8, 0.5 * len(cbc) + 1.8))
    ys = list(range(len(cbc)))[::-1]
    for yy, (_, r) in zip(ys, cbc.iterrows()):
        ax.barh(yy, r["ameliorees"], height=0.6, color=BETTER)
        ax.barh(yy, -r["degradees"], height=0.6, color=WORSE)
        star = " *" if r["p_mcnemar"] < 0.05 else ""
        ax.text(r["ameliorees"] + 3, yy, f"net {r['gain_net_points']:+.1f} pts{star}",
                va="center", fontsize=8, color=TEXT)
    ax.axvline(0, color=TEXT2, lw=1)
    short = lambda c: label(c).replace("20 passages, bon en", "pos.").replace("RAG BM25+emb. (RRF), ", "RAG ")
    ax.set_yticks(ys)
    ax.set_yticklabels([f"{short(a)}  →  {short(b)}" for a, b in zip(cbc["de"], cbc["vers"])], fontsize=8)
    ax.set_xlabel("nombre de questions  (à gauche : dégradées, à droite : améliorées)")
    ax.grid(axis="y", visible=False)
    lim = max(cbc["ameliorees"].max(), cbc["degradees"].max())
    ax.set_xlim(-lim * 1.1, lim * 1.6)
    fig.legend([plt.Rectangle((0, 0), 1, 1, color=BETTER), plt.Rectangle((0, 0), 1, 1, color=WORSE)],
               ["améliorées (faux → juste)", "dégradées (juste → faux)"], loc="lower center", ncol=2, fontsize=8)
    ax.set_title("Cas par cas entre deux réglages (* : McNemar p < 0,05)")
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(f"{FIG_DIR}/fig5_cas_par_cas.png", facecolor="white")
    plt.close(fig)
    print("  figure :", f"{FIG_DIR}/fig5_cas_par_cas.png")

# --- Figure 6 : niveau 2, précision selon le rang du bon passage ---
if "rag_rrf_k20" in set(dk["condition"]) and test_rank:
    s = dk[dk["condition"] == "rag_rrf_k20"].copy()
    s["rang"] = [gold_rank_of(q, "rrf") for q in s["qid"]]
    bins = [(1, 1), (2, 3), (4, 5), (6, 10), (11, 15), (16, 20)]
    xs, accs, ns = [], [], []
    for a, b in bins:
        part = s[(s["rang"] >= a) & (s["rang"] <= b)]
        if len(part):
            xs.append(f"{a}" if a == b else f"{a}-{b}")
            accs.append(100 * part["correct"].mean())
            ns.append(len(part))
    fig, ax = plt.subplots(figsize=(6.4, 4))
    ax.bar(xs, accs, width=0.6, color=LEVEL_COLOR[2])
    for i, (v, n) in enumerate(zip(accs, ns)):
        ax.text(i, v + 1.5, f"{v:.0f} %", ha="center", color=TEXT, fontsize=8.5, fontweight="bold")
        ax.text(i, 2, f"n = {n}", ha="center", color="white", fontsize=7.5)
    ax.set_ylim(0, 100)
    ax.set_xlabel("Rang du bon passage dans le classement RRF (= sa place dans le prompt)")
    ax.set_ylabel("Précision (%)")
    ax.grid(axis="x", visible=False)
    ax.set_title("Niveau 2 (k = 20) : précision selon la place du bon passage")
    save(fig, "fig6_niveau2_precision_par_rang.png")

# --- Figure 7 : coût (longueur du prompt) contre précision ---
fig, ax = plt.subplots(figsize=(7, 4.2))
pts = []
for _, r in tab.iterrows():
    ax.scatter(r["prompt_tokens_moy"], r["precision_%"], s=55, color=LEVEL_COLOR[int(r["niveau"])],
               edgecolor="white", linewidth=1.5, zorder=3)
    name = r["libelle"].replace("20 passages, bon en", "position").replace("RAG BM25+emb. (RRF), ", "RAG ")
    pts.append([r["prompt_tokens_moy"], r["precision_%"], name])
# on décale les étiquettes de points proches pour qu'elles ne se chevauchent pas
xmax = max(p[0] for p in pts)
pts.sort(key=lambda p: p[1])
placed = []
for x, y, name in pts:
    ly, moved = y, True
    while moved:
        moved = False
        for px, py in placed:
            if abs(px - x) < 0.12 * xmax and abs(py - ly) < 4.5:
                ly, moved = py + 4.5, True
    placed.append((x, ly))
    ax.annotate(name, (x, y), xytext=(x + 0.02 * xmax, ly), textcoords="data", fontsize=7, color=TEXT2,
                va="center", arrowprops={"arrowstyle": "-", "color": "#bdbdbd", "lw": 0.6} if ly != y else None)
ax.set_xlim(-0.03 * xmax, xmax * 1.35)
ax.set_xlabel("Longueur moyenne du prompt (jetons)")
ax.set_ylabel("Précision (%)")
ax.set_ylim(-3, 100)
handles = [plt.Line2D([], [], marker="o", ls="", color=LEVEL_COLOR[l]) for l in sorted(set(tab["niveau"]))]
ax.legend(handles, [f"Niveau {l}" for l in sorted(set(tab["niveau"]))], loc="upper center", ncol=4, fontsize=8)
ax.set_title("Coût contre précision : plus de contexte n'aide pas toujours")
save(fig, "fig7_cout_precision.png")

# --- Figure 8 : abstention ---
if abst_tab is not None:
    fig, ax = plt.subplots(figsize=(8, 0.5 * len(abst_tab) + 1.8))
    ys = list(range(len(abst_tab)))[::-1]
    parts = [("abstient_%", "s'abstient (bonne réaction)", "#257de0"),
             ("faux_%", "répond faux (hallucination)", "#f47230"),
             ("juste_de_memoire_%", "répond juste (de mémoire)", "#00b894")]
    for yy, (_, r) in zip(ys, abst_tab.iterrows()):
        left = 0
        for col, _, color in parts:
            ax.barh(yy, r[col], left=left, height=0.6, color=color, edgecolor="white", linewidth=2)
            if r[col] >= 8:
                ax.text(left + r[col] / 2, yy, f"{r[col]:.0f} %", ha="center", va="center", color="white", fontsize=8)
            left += r[col]
    ax.set_yticks(ys)
    ax.set_yticklabels([f"N{n} - {l}" for n, l in zip(abst_tab["niveau"], abst_tab["libelle"])], fontsize=8)
    ax.set_xlim(0, 100)
    ax.set_xlabel("Part des réponses (%)")
    ax.grid(axis="y", visible=False)
    fig.legend([plt.Rectangle((0, 0), 1, 1, color=c) for _, _, c in parts], [l for _, l, _ in parts],
               loc="lower center", ncol=3, fontsize=8)
    ax.set_title(f"Abstention : {len(abst_qids)} questions dont on a retiré le bon passage")
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(f"{FIG_DIR}/fig8_abstention.png", facecolor="white")
    plt.close(fig)
    print("  figure :", f"{FIG_DIR}/fig8_abstention.png")

with open("eval_output.txt", "w", encoding="utf-8") as fh:
    fh.write("\n".join(lines_out))
print("\nSortie complète enregistrée : eval_output.txt")
