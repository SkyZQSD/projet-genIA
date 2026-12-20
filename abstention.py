# Est-ce que le modèle dit qu'il ne sait pas ?
# Le prompt des auteurs ne le demande pas, mais Qwen le fait souvent tout seul
# ("The search results do not provide..."). On le repère avec quelques regex,
# c'est approximatif. Chaque réponse est classée juste / abstient / faux, dans cet ordre.
import re

from metrics import best_subspan_em

ABSTENTION_PATTERNS = [
    r"\b(i )?(do not|don't|dont) know\b",
    r"\b(not|no longer) (provided|mentioned|specified|stated|given|included|available|found|listed|clear)\b",
    r"\b(does|do|did) not (provide|mention|specify|state|contain|include|say|indicate|give|list)\b",
    r"\b(doesn't|don't|didn't) (provide|mention|specify|state|contain|include|say|indicate|give|list)\b",
    r"\bno (information|mention|relevant|specific|details?|data|answer)\b",
    r"\b(cannot|can't|can not|unable to|not possible to) (be )?(determine|answer|find|provide|identify|say|tell|confirm)",
    r"\bnone of the (provided |given )?(search results|documents|results|passages)\b",
    r"\b(insufficient|not enough) (information|context|data)\b",
    r"\bthere is no\b.*\b(information|mention|record)\b",
]
_ABST_RE = re.compile("|".join(ABSTENTION_PATTERNS), flags=re.IGNORECASE)


def is_abstention(model_output):
    # on regarde toute la réponse, pas seulement la 1re ligne
    return bool(_ABST_RE.search(str(model_output)))


def outcome(model_output, answers):
    if best_subspan_em(str(model_output), answers) == 1.0:
        return "juste"
    if is_abstention(model_output):
        return "abstient"
    return "faux"


if __name__ == "__main__":
    assert is_abstention("The search results do not provide information about the winner.")
    assert is_abstention("I don't know.")
    assert is_abstention("None of the search results mention this.")
    assert not is_abstention("Wilhelm Conrad Röntgen won the first Nobel Prize in Physics.")
    print("abstention.py OK")
