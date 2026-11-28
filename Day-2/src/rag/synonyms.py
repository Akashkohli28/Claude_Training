"""Small clinical synonym map used for lexical matching (e.g. 'shortness of breath' == 'dyspnea')."""
from __future__ import annotations

import re

SYNONYM_GROUPS: dict[str, list[str]] = {
    "dyspnea": ["dyspnea", "dyspnoea", "shortness of breath", "breathlessness", "difficulty breathing"],
    "myocardial_infarction": ["myocardial infarction", "heart attack"],
    "hypertension": ["hypertension", "high blood pressure"],
    "pyrexia": ["pyrexia", "fever"],
    "emesis": ["emesis", "vomiting"],
    "cephalalgia": ["cephalalgia", "headache"],
    "pruritus": ["pruritus", "itching"],
    "edema": ["edema", "oedema", "swelling"],
    "adverse_event": ["adverse event", "adverse reaction", "side effect"],
    "serious_adverse_event": ["serious adverse event", "sae"],
    "hepatotoxicity": ["hepatotoxicity", "liver toxicity", "liver injury"],
    "fatigue": ["fatigue", "tiredness"],
    "contraindication": ["contraindication", "exclusion criteria"],
}

_PHRASE_TO_GROUP = {p: g for g, phrases in SYNONYM_GROUPS.items() for p in phrases}
_PATTERN = re.compile(
    r"\b(" + "|".join(re.escape(p) for p in sorted(_PHRASE_TO_GROUP, key=len, reverse=True)) + r")\b",
    re.I,
)


def synonym_tags(text: str) -> list[str]:
    """Return canonical tags (syn_<group>) for every clinical phrase found in text."""
    tags = []
    for m in _PATTERN.finditer(text or ""):
        tag = "syn_" + _PHRASE_TO_GROUP[m.group(1).lower()]
        if tag not in tags:
            tags.append(tag)
    return tags
