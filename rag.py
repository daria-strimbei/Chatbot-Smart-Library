import chromadb
from openai import OpenAI
from src.config import (
    OPENAI_API_KEY,
    EMBEDDING_MODEL,
    CHROMA_PATH,
    COLLECTION_NAME,
    validate_env,
)

# Validează variabilele de mediu pentru a asigura configurarea corectă
validate_env()

# Inițializează clientul OpenAI pentru generarea embedding-urilor
client = OpenAI(api_key=OPENAI_API_KEY)


def get_embedding(text: str) -> list[float]:
    # Generează un embedding (reprezentare vectorială) pentru textul dat
    # Acest embedding este folosit pentru căutarea semantică în baza de date vectorială
    clean_text = text.strip()
    if not clean_text:
        raise ValueError("Textul pentru embedding nu poate fi gol.")

    response = client.embeddings.create(
        model=EMBEDDING_MODEL,
        input=clean_text
    )
    return response.data[0].embedding


def get_collection():
    # Obține colecția ChromaDB pentru căutări
    # Dacă colecția nu există, ridică o eroare cu instrucțiuni pentru utilizator
    chroma = chromadb.PersistentClient(path=CHROMA_PATH)
    try:
        return chroma.get_collection(COLLECTION_NAME)
    except Exception as exc:
        raise RuntimeError(
            f"Colecția '{COLLECTION_NAME}' nu există. Rulează mai întâi ingest.py."
        ) from exc


def search(query: str, n_results: int = 4) -> dict:
    # Caută în baza de date vectorială folosind query-ul dat
    # Returnează documentele cele mai relevante, metadatele și distanțele
    if not query.strip():
        raise ValueError("Query-ul nu poate fi gol.")

    # Obține colecția din ChromaDB
    collection = get_collection()

    # Execută căutarea semantică folosind embedding-ul query-ului
    results = collection.query(
        query_embeddings=[get_embedding(query)],
        n_results=n_results
    )

    # Extrage rezultatele din răspunsul ChromaDB
    documents = results.get("documents", [[]])[0]
    metadatas = results.get("metadatas", [[]])[0]
    distances = results.get("distances", [[]])[0]

    # Verifică dacă s-au găsit rezultate valide
    if not documents or not metadatas:
        raise RuntimeError("Nu am găsit rezultate relevante în vector store.")

    # Returnează rezultatele structurate
    return {
        "documents": documents,
        "metadatas": metadatas,
        "distances": distances
    }