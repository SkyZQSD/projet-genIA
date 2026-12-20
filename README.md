# Reproduire « Lost in the Middle » et l'atténuer par le RAG

Projet IA générative (DATA&IA, parcours Texte) — Julien et Paul.

On reproduit l'effet décrit par Liu et al., *Lost in the Middle: How Language Models Use Long Contexts* (TACL 2024) : un LLM retrouve moins bien une information placée **au milieu** d'un long contexte qu'au début ou à la fin. On mesure ensuite si un RAG, qui choisit quels passages entrent dans le prompt et dans quel ordre, corrige le problème.

| Niveau | Ce que reçoit le modèle | Résultat (354 questions) |
|---|---|---|
| 0 | La question seule, puis avec le bon passage seul | 29,2 % → 87,2 % (sur 500 questions) |
| 1 | 20 passages, le bon en position 1, 5, 10, 15 ou 20 | 47,2 / 40,7 / 40,7 / 39,3 / 49,7 % : **courbe en U reproduite** (milieu 9 points sous la fin) |
| 2 | Les 5, 10 ou 20 premiers passages classés par BM25 + embeddings (fusion RRF) | 43,5 / 42,7 / 42,9 % |
| 3 | Reclassement par cross-encoder, puis meilleurs passages au début et à la fin | 45,8 / 42,9 / 45,5 % (+2,5 points sur le niveau 2 à k = 20, sous le seuil de 3) |

## Contenu du dépôt

| Fichier | Rôle |
|---|---|
| `projet_genIA.ipynb` | Le notebook Colab : tout le projet, niveau par niveau |
| `metrics.py` | La métrique des auteurs (« best subspan exact match »), réécrite à la main |
| `retrieval.py` | BM25 et la fusion RRF, écrits à la main |
| `abstention.py` | Détection des réponses « je ne sais pas » |
| `eval.py` | Recalcule **tous** les chiffres du rapport à partir de `results.csv` et trace les 8 figures |
| `results.csv` | Une ligne par essai : niveau, condition, question, réponse du modèle, jetons, latence, graine, date |
| `test_ids.json` | Les 500 questions de test (graine 42), figées avant toute mesure |
| `abstention_ids.json` | Les 40 questions sans bon passage (ajout daté du 18/12/2026, avant le niveau 2) |
| `rankings.json` | Le classement des 20 passages de chaque question par BM25, embeddings, RRF et cross-encoder |
| `figures/` | Les 8 figures du rapport |
| `summary.csv`, `recall_at_k.csv`, `cas_par_cas.csv`, `abstention.csv` | Les tableaux produits par `eval.py` |
| `eval_output.txt`, `demandes_typiques.txt` | La sortie complète d'`eval.py`, dont les erreurs commentées et les 3 demandes typiques |

## Recalculer les chiffres du rapport (sans GPU, quelques secondes)

```bash
pip install pandas matplotlib
python eval.py results.csv
```

(`requirements.txt` liste aussi ce qu'il faut pour relancer les expériences.)

`eval.py` n'appelle jamais le modèle : il relit `results.csv`, re-note chaque réponse avec `metrics.py`, puis écrit les tableaux, `eval_output.txt` et les figures dans `figures/`.

## Tout relancer depuis zéro (GPU nécessaire)

1. Ouvrir `projet_genIA.ipynb` dans Google Colab.
2. Exécution > Modifier le type d'exécution > **GPU T4**.
3. Exécution > **Tout exécuter**, puis autoriser l'accès à Google Drive (cellule 2). Tout est écrit dans `Mon Drive/lost_in_the_middle/`.

Les données des auteurs (licence MIT) sont téléchargées automatiquement depuis [github.com/nelson-liu/lost-in-the-middle](https://github.com/nelson-liu/lost-in-the-middle). Les modèles viennent de Hugging Face : `Qwen/Qwen2.5-3B-Instruct`, `BAAI/bge-small-en-v1.5`, `cross-encoder/ms-marco-MiniLM-L-6-v2`.

**Durée sur un T4 gratuit** : environ 15 min par condition à 20 passages, soit environ 3 h au total (niveau 0 : quelques minutes ; niveau 1 : 1 h 10 ; niveau 2 : 25 min ; niveau 3 : 1 h).

**Reprise automatique** : chaque essai est écrit dans `results.csv` dès qu'il est calculé. Si Colab se déconnecte, relancer « Tout exécuter » : les essais déjà faits sont sautés.

## Protocole (figé avant la première mesure)

- **Données** : 2 655 questions de Natural Questions préparées par les auteurs ; pour chacune, le passage Wikipédia qui contient la réponse et 19 distracteurs proches.
- **Jeu de test** : 500 questions tirées avec la graine 42. Les 146 réussies sans aucun passage sont retirées des niveaux 1 à 3 (la position ne change rien pour elles) : il en reste 354.
- **Génération** : Qwen2.5-3B-Instruct en float16, prompt exact des auteurs, décodage glouton, 100 jetons au plus.
- **Métrique** : une réponse est juste si l'une des réponses attendues, normalisée, apparaît dans la première ligne de la sortie (règle des auteurs).
- **Un seul changement à la fois** : les retrievers classent les 20 passages déjà utilisés au niveau 1 ; au niveau 3, le reranking et le réordonnancement sont mesurés séparément.
- **Critères de réussite** : courbe en U si le milieu est au moins 5 points sous la meilleure extrémité ; RAG avancé utile s'il gagne au moins 3 points sur le niveau 2 à 20 passages.
- **Comparaisons** : en moyenne, avec intervalle de confiance à 95 % (Wilson), et question par question (test de McNemar exact, écrit à la main).

## Composants écrits sans framework

BM25, fusion RRF, métrique « best subspan exact match », réordonnancement « aux deux bouts », intervalle de Wilson et test de McNemar.

## Licences

- Données : © les auteurs de *Lost in the Middle*, licence MIT ; issues de Natural Questions (Google).
- Modèles : Qwen2.5-3B-Instruct (Qwen Research License, usage non commercial), bge-small-en-v1.5 (MIT), ms-marco-MiniLM-L-6-v2 (Apache 2.0).

## Usage des assistants IA

Claude (Anthropic) a écrit et commenté le code du notebook et d'`eval.py`, l'a exécuté dans notre session Colab, et a rédigé un premier jet du rapport, de ce README et du support de la vidéo. Le détail est dans le rapport, section 6.
