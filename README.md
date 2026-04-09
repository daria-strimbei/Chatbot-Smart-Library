# 🤖 Smart Librarian - AI Book Recommendation System

Un sistem inteligent de recomandare a cărților care combină puterea inteligenței artificiale cu căutarea semantică pentru a oferi recomandări personalizate și precise.

## ✨ Caracteristici

- **Recomandări Inteligente**: Folosește GPT pentru a înțelege preferințele utilizatorilor și a recomanda cărți relevante
- **Căutare Semantică**: Implementează RAG (Retrieval-Augmented Generation) cu ChromaDB pentru căutări precise în baza de date
- **Tool Calling**: Permite obținerea automată a rezumatelor complete pentru cărțile recomandate
- **Interfață Modernă**: Aplicație web interactivă construită cu Streamlit
- **Moderare Conținut**: Sistem de filtrare a conținutului pentru siguranță
- **Fallback Web**: Căutare externă când nu găsește în colecția locală

## 🏗️ Arhitectură

```
📁 Project Structure
├── app.py                 # Aplicația principală Streamlit
├── ingest.py             # Script pentru indexarea cărților în ChromaDB
├── README.md             # Acest fișier
├── data/
│   └── books.json        # Baza de date cu cărți
├── db/                   # Baza de date vectorială ChromaDB
├── src/
│   ├── chatbot.py        # Logica principală a chatbot-ului
│   ├── config.py         # Configurații și validare mediu
│   ├── key.env           # Chei API (nu în git)
│   ├── moderation.py     # Sistem de moderare conținut
│   ├── rag.py            # Modul RAG pentru căutare semantică
│   └── tools.py          # Funcții tool pentru OpenAI
└── requirements.txt      # Dependențe Python
```

## 🚀 Instalare și Configurare

### Cerințe Sistem
- Python 3.10 sau mai nou
- Cont OpenAI cu API key activ

### 1. Clonare Repository
```bash
git clone <repository-url>
cd python-courses
```

### 2. Instalare Dependențe
```bash
pip install -r requirements.txt
```

### 3. Configurare API Key
Creați fișierul `src/key.env` cu cheia dumneavoastră OpenAI:
```env
OPENAI_API_KEY=sk-your-openai-api-key-here
```

### 4. Pregătire Baza de Date
Indexați cărțile în baza de date vectorială:
```bash
python ingest.py
```

## 🎯 Utilizare

### Lansare Aplicație
```bash
streamlit run app.py
```

Aplicația va fi disponibilă la `http://localhost:8501`

### Funcționalități Disponibile

1. **Chat cu Bibliotecarul**: Discutați natural despre preferințele dumneavoastră de lectură
2. **Recomandări Personalizate**: Sistemul înțelege genurile, temele și stilurile preferate
3. **Rezumat Complet**: Pentru cărțile recomandate, obțineți automat rezumatul detaliat
4. **Istoric Conversații**: Păstrați contextul conversației pentru recomandări mai bune
5. **Ștergere Istoric**: Curățați conversația când doriți să începeți o discuție nouă

## 🔧 Configurare Avansată

### Variabile de Mediu
Editați `src/config.py` pentru a modifica:
- Modelul OpenAI folosit
- Praguri pentru căutare semantică
- Setări de moderare
- Căi pentru fișiere

### Adăugare Cărți Noi
1. Editați `data/books.json` cu formatul:
```json
{
  "title": "Titlul Cărții",
  "author": "Nume Autor",
  "themes": ["temă1", "temă2"],
  "summary_short": "Rezumat scurt",
  "summary_full": "Rezumat detaliat complet"
}
```
2. Rulați `python ingest.py` pentru reindexare

## 🛠️ Dezvoltare

### Structura Codului
- **app.py**: Interfața utilizator cu Streamlit
- **src/chatbot.py**: Logica de conversație și recomandări
- **src/rag.py**: Sistemul RAG pentru căutare semantică
- **src/tools.py**: Funcții helper și tool-uri OpenAI
- **src/moderation.py**: Filtrare conținut
- **src/config.py**: Configurații centralizate

## 📊 Tehnologii Folosite

- **Frontend**: Streamlit
- **AI/ML**: OpenAI GPT-4, Embeddings API
- **Vector Database**: ChromaDB
- **Search**: Semantic search cu cosine similarity
- **Tools**: OpenAI Function Calling
- **Moderation**: OpenAI Moderation API