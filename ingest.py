import json
import chromadb
from openai import OpenAI
from src.config import (
    OPENAI_API_KEY,
    EMBEDDING_MODEL,
    CHROMA_PATH,
    COLLECTION_NAME,
    BOOKS_PATH,
    validate_env,
)

# Validează variabilele de mediu pentru a asigura că toate setările sunt corecte
validate_env()

# Inițializează clientul OpenAI cu cheia API
client = OpenAI(api_key=OPENAI_API_KEY)


def get_embedding(text: str) -> list[float]:
    # Generează un embedding (reprezentare vectorială) pentru textul dat folosind modelul OpenAI
    # Acest embedding va fi folosit pentru căutarea semantică în baza de date vectorială
    response = client.embeddings.create(
        model=EMBEDDING_MODEL,
        input=text.strip()
    )
    return response.data[0].embedding


def build_document(book: dict) -> str:
    # Construiește un document text formatat din datele unei cărți
    # Acest document va fi indexat în ChromaDB pentru căutare semantică
    # Include titlul, autorul, temele, și rezumatele pentru o reprezentare completă
    return (
        f"Title: {book['title']}\n"
        f"Author: {book['author']}\n"
        f"Themes: {', '.join(book['themes'])}\n"
        f"Short summary: {book['summary_short']}\n"
        f"Full summary: {book['summary_full']}\n"
        f"This book is a good fit for readers interested in: {', '.join(book['themes'])}."
    )


def run() -> None:
    # Funcția principală care încarcă datele cărților și le indexează în ChromaDB

    # Inițializează clientul ChromaDB persistent (salvează datele pe disc)
    chroma = chromadb.PersistentClient(path=CHROMA_PATH)

    # Șterge colecția existentă dacă există (pentru a recrea indexul de la zero)
    try:
        chroma.delete_collection(COLLECTION_NAME)
    except Exception:
        pass

    # Creează o nouă colecție în ChromaDB pentru stocarea cărților
    collection = chroma.create_collection(COLLECTION_NAME)

    # Încarcă datele cărților din fișierul JSON
    with open(BOOKS_PATH, "r", encoding="utf-8") as f:
        books = json.load(f)

    # Verifică dacă avem suficiente cărți pentru un index util
    if len(books) < 10:
        raise ValueError("Fișierul books.json trebuie să conțină minim 10 cărți.")

    # Inițializează listele pentru documente, embeddings, metadate și ID-uri
    documents = []
    embeddings = []
    metadatas = []
    ids = []

    # Procesează fiecare carte din lista încărcată
    for i, book in enumerate(books):
        # Construiește documentul text pentru cartea curentă
        doc = build_document(book)
        documents.append(doc)

        # Generează embedding-ul pentru document (reprezentare vectorială pentru căutare)
        embeddings.append(get_embedding(doc))

        # Creează metadatele pentru carte (informații suplimentare pentru filtrare)
        metadatas.append({
            "title": book["title"],
            "author": book["author"],
            "themes": ", ".join(book["themes"])
        })

        # Adaugă un ID unic pentru fiecare carte (folosind indexul ca string)
        ids.append(str(i))

    # Adaugă toate documentele, embeddings-urile, metadatele și ID-urile în colecția ChromaDB
    collection.add(
        ids=ids,
        documents=documents,
        embeddings=embeddings,
        metadatas=metadatas
    )

    # Confirmă succesul operațiunii
    print("Indexul ChromaDB a fost creat cu succes.")


if __name__ == "__main__":
    # Rulează script-ul când este executat direct (nu importat ca modul)
    run()