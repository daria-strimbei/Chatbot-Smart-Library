import os
from dotenv import load_dotenv

load_dotenv("src/key.env")

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "").strip()
CHAT_MODEL = os.getenv("CHAT_MODEL", "gpt-4.1-mini")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "text-embedding-3-small")

CHROMA_PATH = os.getenv("CHROMA_PATH", "db")
COLLECTION_NAME = os.getenv("COLLECTION_NAME", "books")
BOOKS_PATH = os.getenv("BOOKS_PATH", "data/books.json")


def validate_env() -> None:
    if not OPENAI_API_KEY:
        raise ValueError(
            "Lipsește OPENAI_API_KEY. Adaugă cheia într-un fișier .env."
        )