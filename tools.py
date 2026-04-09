import json
from difflib import get_close_matches
from functools import lru_cache
from src.config import BOOKS_PATH


@lru_cache(maxsize=1)
def load_books() -> list[dict]:
    # Încarcă datele cărților din fișierul JSON cu caching pentru performanță
    # Folosește LRU cache pentru a evita reîncărcarea fișierului la fiecare apel
    with open(BOOKS_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


def get_summary_by_title(title: str) -> str:
    # Returnează rezumatul complet al unei cărți pe baza titlului
    # Mai întâi încearcă potrivirea exactă, apoi fuzzy matching dacă nu găsește
    books = load_books()

    # Normalizează titlul pentru comparație case-insensitive
    normalized_title = title.strip().lower()
    for book in books:
        if book["title"].strip().lower() == normalized_title:
            return book["summary_full"]

    # Dacă nu găsește potrivire exactă, încearcă fuzzy matching
    all_titles = [book["title"] for book in books]
    close_matches = get_close_matches(title, all_titles, n=1, cutoff=0.6)

    if close_matches:
        matched_title = close_matches[0]
        for book in books:
            if book["title"] == matched_title:
                return book["summary_full"]

    # Returnează mesaj de eroare dacă nu găsește nimic
    return "Nu am găsit rezumatul complet pentru acest titlu."


def get_all_titles() -> list[str]:
    # Returnează lista tuturor titlurilor de cărți disponibile
    # Folosit pentru a obține titlurile pentru căutări sau liste
    return [book["title"] for book in load_books()]


# Definirea tool-urilor pentru OpenAI function calling
# Acest tool permite modelului AI să apeleze funcția get_summary_by_title
OPENAI_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_summary_by_title",
            "description": "Returnează rezumatul complet pentru titlul exact al unei cărți recomandate din baza locală.",
            "parameters": {
                "type": "object",
                "properties": {
                    "title": {
                        "type": "string",
                        "description": "Titlul exact al cărții recomandate."
                    }
                },
                "required": ["title"],
                "additionalProperties": False
            }
        }
    }
]