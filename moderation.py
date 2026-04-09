import re
import unicodedata

BAD_WORDS = {
    "idiot", "prostu", "prost", "stupid", "fool", "fuck", "fucker",
    "cretin", "cretina", "imbecil", "imbecila", "bou", "nesimtit",
    "nesimtita", "dracu", "naibii"
}


def normalize_text(text: str) -> str:
    text = text.lower()
    text = unicodedata.normalize("NFKD", text)
    text = "".join(ch for ch in text if not unicodedata.combining(ch))
    return text


def is_inappropriate(text: str) -> bool:
    normalized = normalize_text(text)
    tokens = re.findall(r"\b\w+\b", normalized)
    return any(token in BAD_WORDS for token in tokens)