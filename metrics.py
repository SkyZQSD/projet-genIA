# Métrique des auteurs ("best subspan exact match"), réécrite à la main.
# Une réponse est juste si une des réponses attendues apparaît telle quelle
# (après normalisation) dans la première ligne de la sortie du modèle.
# Le notebook et eval.py importent ce fichier, donc la note est la même partout.
import re
import string

PUNCTUATION = set(string.punctuation)


def normalize_answer(s):
    """Normalisation façon SQuAD : minuscules, sans ponctuation ni articles."""
    s = s.lower()
    s = "".join(ch for ch in s if ch not in PUNCTUATION)
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def first_line(model_output):
    # les auteurs ne gardent que la 1re ligne (scripts/evaluate_qa_responses.py)
    return model_output.strip().split("\n")[0].strip()


def best_subspan_em(prediction, ground_truths):
    pred = normalize_answer(first_line(prediction))
    for gt in ground_truths:
        if normalize_answer(gt) in pred:
            return 1.0
    return 0.0
