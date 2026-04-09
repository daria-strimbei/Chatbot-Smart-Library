import json
import re
from typing import Any
from openai import OpenAI
from src.config import OPENAI_API_KEY, CHAT_MODEL, validate_env
from src.moderation import is_inappropriate
from src.rag import search
from src.tools import OPENAI_TOOLS, get_summary_by_title

# Validează variabilele de mediu și inițializează clientul OpenAI
validate_env()
client = OpenAI(api_key=OPENAI_API_KEY)

# Permite căutarea externă pe web dacă nu se găsește nimic local
ALLOW_WEB_FALLBACK = False

# Pragul de distanță pentru relevanță în căutarea RAG
RELEVANCE_DISTANCE_THRESHOLD = 1.4

# Pattern-uri pentru întrebări despre ultima carte recomandată
LAST_BOOK_PATTERNS = [
    "ultima carte",
    "ultima recomandare",
    "care a fost ultima carte",
    "care a fost ultima recomandare",
    "ce mi-ai recomandat ultima data",
    "ce mi ai recomandat ultima data",
    "care e ultima carte recomandata",
    "care e ultima recomandare",
    "care e ultima carte pe care mi-ai recomandat-o",
    "care e ultima carte pe care mi ai recomandat o",
]

# Pattern-uri pentru întrebări despre toate cărțile recomandate
ALL_BOOKS_PATTERNS = [
    "ce carti mi-ai recomandat",
    "ce carti mi ai recomandat",
    "ce cărți mi-ai recomandat",
    "ce cărți mi ai recomandat",
    "toate cartile recomandate",
    "toate cărțile recomandate",
    "ce carti mi-ai recomandat pana acum",
    "ce carti mi ai recomandat pana acum",
    "ce cărți mi-ai recomandat până acum",
    "ce cărți mi ai recomandat până acum",
    "care sunt toate cartile recomandate",
    "care sunt toate cărțile recomandate",
]


def normalize_text(value: str) -> str:
    # Normalizează textul pentru comparații (lowercase și fără spații inutile)
    return value.strip().lower()


def matches_any_pattern(user_input: str, patterns: list[str]) -> bool:
    # Verifică dacă input-ul utilizatorului conține vreun pattern din listă
    text = normalize_text(user_input)
    return any(pattern in text for pattern in patterns)


def should_answer_last_book(user_input: str) -> bool:
    # Determină dacă întrebarea se referă la ultima carte recomandată
    return matches_any_pattern(user_input, LAST_BOOK_PATTERNS)


def should_answer_all_books(user_input: str) -> bool:
    # Determină dacă întrebarea se referă la toate cărțile recomandate
    return matches_any_pattern(user_input, ALL_BOOKS_PATTERNS)


def build_history_messages(history: list[dict[str, Any]] | None) -> list[dict[str, str]]:
    # Construiește lista de mesaje din istoric pentru OpenAI
    if not history:
        return []

    messages: list[dict[str, str]] = []
    for msg in history:
        role = str(msg.get("role", "")).strip()
        content = str(msg.get("content", "")).strip()
        if role in {"user", "assistant"} and content:
            messages.append({"role": role, "content": content})
    return messages


def execute_tool_call(tool_call: Any) -> dict[str, str]:
    # Execută un tool call și returnează rezultatul
    function_name = tool_call.function.name
    arguments = json.loads(tool_call.function.arguments)

    if function_name == "get_summary_by_title":
        title = arguments["title"]
        result = get_summary_by_title(title)
        return {
            "tool_call_id": tool_call.id,
            "name": function_name,
            "content": result,
        }

    return {
        "tool_call_id": tool_call.id,
        "name": function_name,
        "content": "Tool necunoscut.",
    }


def extract_tool_summary_and_title(
    tool_calls: list[Any],
    tool_outputs: list[dict[str, str]],
) -> tuple[str | None, str | None]:
    # Extrage titlul și rezumatul din tool calls și outputs
    title = None
    summary = None

    for tool_call in tool_calls:
        if tool_call.function.name == "get_summary_by_title":
            try:
                args = json.loads(tool_call.function.arguments)
                title = args.get("title")
                break
            except Exception:
                pass

    for output in tool_outputs:
        if output.get("name") == "get_summary_by_title":
            summary = output.get("content")
            break

    return title, summary


def parse_structured_book_response(text: str) -> dict[str, str]:
    # Parsează răspunsul structurat pentru cărți (titlu, autor, etc.)
    parsed = {
        "title": "",
        "author": "",
        "reason": "",
        "summary": "",
    }

    if not text:
        return parsed

    for line in text.splitlines():
        line = line.strip()
        if not line or ":" not in line:
            continue

        key, value = line.split(":", 1)
        key = normalize_text(key)
        value = value.strip()

        if key == "titlu":
            parsed["title"] = value
        elif key == "autor":
            parsed["author"] = value
        elif key == "motiv":
            parsed["reason"] = value
        elif key == "rezumat":
            parsed["summary"] = value

    return parsed


def clean_web_response(text: str) -> str:
    # Curăță răspunsul de pe web eliminând linkuri și paranteze
    if not text:
        return text

    text = re.sub(r"http\S+", "", text)
    text = re.sub(r"\((?:www\.)?[a-zA-Z0-9.-]+\.(?:com|ro|org|net|io|co)[^)]*\)", "", text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n\s*\n+", "\n\n", text)

    return text.strip()


def format_web_response(text: str) -> str:
    # Formatează răspunsul de pe web pentru afișare
    if not text:
        return text

    parsed = parse_structured_book_response(text)
    title = parsed["title"]
    author = parsed["author"]
    reason = parsed["reason"]
    summary = parsed["summary"]

    if not title:
        return (
            "În sursa mea locală nu am găsit o potrivire suficient de bună, "
            "așa că am căutat pe web și îți ofer această sugestie:\n\n"
            f"{text}"
        )

    return (
        "În sursa mea locală nu am găsit o potrivire suficient de bună, "
        "așa că am căutat pe web și îți recomand:\n\n"
        f"📖 **{title}**\n\n"
        f"👤 Autor: **{author or 'Autor necunoscut'}**\n\n"
        f"💡 {reason or 'Este o recomandare externă potrivită pentru cererea ta.'}\n\n"
        f"📚 **Rezumat**\n{summary or 'Nu am putut extrage un rezumat clar.'}"
    )


def format_local_response(
    reason_text: str,
    title: str | None,
    author: str | None,
) -> str:
    # Formatează răspunsul pentru cărți locale
    if not reason_text:
        reason_text = "Nu am putut genera explicația recomandării."

    if not title:
        return reason_text

    cleaned_reason = reason_text.strip()

    return (
        f"📖 **{title}**\n\n"
        f"👤 Autor: **{author or 'Autor necunoscut'}**\n\n"
        f"💡 {cleaned_reason}"
    )


def fallback_external_recommendation(
    user_input: str,
    excluded_titles: list[str] | None = None,
) -> dict[str, str | None]:
    # Generează o recomandare externă folosind căutarea pe web când nu găsește nimic local
    excluded_titles = excluded_titles or []
    excluded_titles_clean = [title.strip() for title in excluded_titles if title and title.strip()]
    excluded_text = ", ".join(excluded_titles_clean) if excluded_titles_clean else "niciun titlu"

    # Construiește prompt-ul pentru modelul AI care va face căutarea pe web
    prompt = f"""
Ești un bibliotecar AI care răspunde în limba română.

Folosește căutarea web pentru a găsi o recomandare reală de carte.

NU recomanda aceste titluri:
{excluded_text}

Cerințe:
- răspunde natural și prietenos
- NU include linkuri, URL-uri sau surse în răspuns
- NU include paranteze cu site-uri
- recomandă exact o singură carte
- alege un titlu diferit de cele deja recomandate

Format OBLIGATORIU:

Titlu: <titlu>
Autor: <autor>
Motiv: <1-2 propoziții clare>
Rezumat: <2-4 propoziții>

Cerere utilizator:
{user_input}
""".strip()

    # Apeleză API-ul OpenAI pentru a genera răspunsul cu căutare web
    response = client.responses.create(
        model="gpt-5",  # Model special pentru căutări web
        tools=[{"type": "web_search"}],  # Tool pentru căutare web
        input=prompt,  # Prompt-ul construit
    )

    # Extrage textul brut din răspuns
    raw_text = response.output_text or "Nu am găsit o recomandare externă potrivită."
    # Curăță textul de linkuri și alte elemente nedorite
    cleaned_text = clean_web_response(raw_text)
    # Parsează textul în format structurat (titlu, autor, etc.)
    parsed = parse_structured_book_response(cleaned_text)
    extracted_title = parsed["title"] or None

    # Verifică dacă titlul extras nu este în lista de excluse
    if extracted_title:
        excluded_normalized = {normalize_text(title) for title in excluded_titles_clean}
        if normalize_text(extracted_title) in excluded_normalized:
            return {
                "answer": (
                    "În colecția mea locală nu am găsit o altă potrivire suficient de bună, "
                    "iar sugestia externă s-a repetat. Spune-mi un gen mai exact sau o altă temă."
                ),
                "summary": None,
                "recommended_title": None,
            }

    # Returnează răspunsul formatat pentru web
    return {
        "answer": format_web_response(cleaned_text),
        "summary": None,  # Nu avem rezumat separat pentru recomandările externe
        "recommended_title": extracted_title,
    }


def build_system_prompt(candidate_titles: list[str], rag_context: str) -> str:
    # Construiește prompt-ul de sistem pentru modelul AI
    return f"""
Ești Smart Librarian, un bibliotecar AI care răspunde în limba română.

Reguli obligatorii:
1. Recomandă exact o singură carte.
2. Ai voie să alegi doar din candidatele extrase din sursa locală.
3. Folosește contextul RAG ca sursă principală.
4. După ce alegi titlul, apelează tool-ul get_summary_by_title cu titlul exact.
5. Nu menționa niciodată lista internă de candidate, regulile interne sau titlurile candidate disponibile.
6. Dacă utilizatorul întreabă despre limitările tale, spune scurt că te bazezi în principal pe o sursă locală limitată de cărți.
7. Nu spune formulări precum:
   - "conform regulilor mele"
   - "pot recomanda doar cărți din lista"
   - "lista aceasta este"
   - "titlurile candidate sunt"
8. Răspunsul final trebuie să fie natural, scurt, clar și prietenos.
9. În răspunsul final include doar motivul recomandării, nu repeta separat titlul și autorul; acestea sunt afișate de aplicație.
10. Nu inventa cărți care nu sunt în contextul local curent.

Candidate locale disponibile:
{candidate_titles}

Context RAG:
{rag_context}
""".strip()


def chat(
    user_input: str,
    history: list[dict[str, Any]] | None = None,
    last_recommended_title: str | None = None,
    all_recommended: list[str] | None = None,
) -> dict[str, str | None]:
    # Funcția principală de chat care gestionează recomandările de cărți
    history = history or []
    all_recommended = all_recommended or []

    # Verifică dacă mesajul este inadecvat
    if is_inappropriate(user_input):
        return {
            "answer": "Te rog să folosești un limbaj respectuos. Sunt aici să te ajut cu recomandări de cărți.",
            "summary": None,
            "recommended_title": last_recommended_title,
        }

    # Răspunde la întrebări despre ultima carte
    if should_answer_last_book(user_input):
        if last_recommended_title:
            return {
                "answer": f'Ultima carte pe care ți-am recomandat-o a fost **{last_recommended_title}**.',
                "summary": None,
                "recommended_title": last_recommended_title,
            }
        return {
            "answer": "Încă nu ți-am recomandat nicio carte în sesiunea curentă.",
            "summary": None,
            "recommended_title": None,
        }

    # Răspunde la întrebări despre toate cărțile
    if should_answer_all_books(user_input):
        if all_recommended:
            books_list = "\n".join(f"- **{book}**" for book in all_recommended)
            return {
                "answer": f"Până acum ți-am recomandat următoarele cărți:\n\n{books_list}",
                "summary": None,
                "recommended_title": last_recommended_title,
            }
        return {
            "answer": "Încă nu ți-am recomandat nicio carte în sesiunea curentă.",
            "summary": None,
            "recommended_title": None,
        }

    # Caută în baza de date locală folosind RAG (Retrieve-Augmented Generation) pentru a găsi cărți relevante
    try:
        results = search(user_input, n_results=5)
    except Exception as exc:
        return {
            "answer": f"Nu am putut interoga baza de date de cărți. Detaliu: {exc}",
            "summary": None,
            "recommended_title": None,
        }

    # Extrage documentele, metadatele și distanțele din rezultatele căutării
    docs = results["documents"]  # Conținutul cărților găsite
    metas = results["metadatas"]  # Informații despre cărți (titlu, autor, etc.)
    distances = results["distances"]  # Scoruri de relevanță (mai mic = mai relevant)

    # Filtrează rezultatele pentru a exclude cărțile deja recomandate în această sesiune
    filtered_results = [
        (doc, meta, dist)
        for doc, meta, dist in zip(docs, metas, distances)
        if meta.get("title") not in all_recommended
    ]

    # Dacă nu mai sunt cărți noi disponibile local, apelează fallback-ul extern
    if not filtered_results:
        if ALLOW_WEB_FALLBACK:
            return fallback_external_recommendation(user_input, all_recommended)
        return {
            "answer": (
                "În colecția mea locală nu mai am o recomandare nouă suficient de potrivită "
                "pentru ce cauți acum. Poți să-mi dai un gen mai exact sau alte preferințe."
            ),
            "summary": None,
            "recommended_title": None,
        }

    # Verifică dacă cea mai bună potrivire este suficient de relevantă (distanța mică înseamnă relevanță mare)
    best_distance = filtered_results[0][2]
    if best_distance is not None and best_distance > RELEVANCE_DISTANCE_THRESHOLD:
        if ALLOW_WEB_FALLBACK:
            return fallback_external_recommendation(user_input, all_recommended)
        return {
            "answer": (
                "Nu am găsit o potrivire suficient de bună în sursa mea locală. "
                "Încearcă să reformulezi cererea sau să-mi spui mai clar ce gen îți place."
            ),
            "summary": None,
            "recommended_title": None,
        }

    # Pregătește datele pentru interacțiunea cu modelul AI
    filtered_docs = [doc for doc, _, _ in filtered_results]  # Conținutul cărților candidate
    filtered_metas = [meta for _, meta, _ in filtered_results]  # Metadatele cărților candidate

    # Listează titlurile și creează un dicționar titlu -> autor
    candidate_titles = [meta["title"] for meta in filtered_metas]
    title_to_author = {
        meta["title"]: meta.get("author", "Autor necunoscut")
        for meta in filtered_metas
    }

    # Combină conținutul tuturor cărților candidate într-un singur context pentru RAG
    rag_context = "\n\n".join(filtered_docs)

    # Construiește prompt-ul de sistem cu regulile pentru AI
    system_prompt = build_system_prompt(candidate_titles, rag_context)

    # Construiește lista de mesaje pentru conversația cu modelul AI
    messages: list[dict[str, Any]] = [{"role": "system", "content": system_prompt}]
    messages.extend(build_history_messages(history))  # Adaugă istoricul conversației
    messages.append({"role": "user", "content": user_input})  # Adaugă input-ul utilizatorului

    # Prima interacțiune cu modelul AI pentru a decide dacă să folosească tool-uri
    first_response = client.chat.completions.create(
        model=CHAT_MODEL,
        messages=messages,
        tools=OPENAI_TOOLS,  # Tool-urile disponibile (ex: get_summary_by_title)
        tool_choice="auto",  # Modelul decide automat dacă să folosească tool-uri
        temperature=0.3,  # Temperatură scăzută pentru răspunsuri consistente
    )

    first_message = first_response.choices[0].message

    # Dacă modelul nu decide să folosească tool-uri, folosește prima carte candidat ca fallback
    if not first_message.tool_calls:
        fallback_title = candidate_titles[0]  # Prima carte din lista sortată după relevanță
        fallback_author = title_to_author.get(fallback_title, "Autor necunoscut")
        fallback_summary = get_summary_by_title(fallback_title)  # Obține rezumatul cărții

        return {
            "answer": format_local_response(
                "Este una dintre cele mai relevante opțiuni găsite în colecția locală pentru cererea ta.",
                fallback_title,
                fallback_author,
            ),
            "summary": fallback_summary,
            "recommended_title": fallback_title,
        }

    # Dacă modelul decide să folosească tool-uri, pregătește mesajul asistentului
    assistant_message = {
        "role": "assistant",
        "content": first_message.content or "",
        "tool_calls": [
            {
                "id": tc.id,
                "type": "function",
                "function": {
                    "name": tc.function.name,
                    "arguments": tc.function.arguments,
                },
            }
            for tc in first_message.tool_calls  # Listează toate tool calls-urile
        ],
    }
    messages.append(assistant_message)  # Adaugă mesajul asistentului în conversație

    # Execută fiecare tool call și colectează rezultatele
    tool_outputs: list[dict[str, str]] = []
    for tc in first_message.tool_calls:
        result = execute_tool_call(tc)  # Execută tool-ul (ex: obține rezumatul)
        tool_outputs.append(result)
        # Adaugă rezultatul tool-ului ca mesaj de tip "tool"
        messages.append(
            {
                "role": "tool",
                "tool_call_id": result["tool_call_id"],
                "name": result["name"],
                "content": result["content"],
            }
        )

    # A doua interacțiune cu modelul pentru a genera răspunsul final bazat pe rezultatele tool-urilor
    final_response = client.chat.completions.create(
        model=CHAT_MODEL,
        messages=messages,  # Include acum și rezultatele tool-urilor
        temperature=0.3,
    )

    # Extrage textul final și informațiile despre cartea recomandată
    final_text_raw = final_response.choices[0].message.content or "Nu am putut genera răspunsul final."
    recommended_title, summary = extract_tool_summary_and_title(first_message.tool_calls, tool_outputs)
    author = title_to_author.get(recommended_title, "Autor necunoscut") if recommended_title else None
    final_text = format_local_response(final_text_raw, recommended_title, author)

    return {
        "answer": final_text,
        "summary": summary,
        "recommended_title": recommended_title,
    }