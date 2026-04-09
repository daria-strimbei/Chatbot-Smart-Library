import streamlit as st
from src.chatbot import chat

# Configurează pagina Streamlit cu titlul aplicației și iconița de prezentare
st.set_page_config(page_title="Smart Librarian", page_icon="📚", layout="centered")

st.title("📚 Smart Librarian")
st.caption("Primești recomandări de cărți bazate pe interesele tale")

st.markdown("""
<style>
section[data-testid="stSidebar"] {
    width: 220px !important;
    min-width: 220px !important;
}

div[data-testid="stChatInput"] > div {
    border: 1px solid #444 !important;
    border-radius: 12px !important;
    box-shadow: none !important;
}

button[data-testid="stChatInputSubmitButton"]:enabled {
    background-color: #4CAF50 !important;
}
</style>
""", unsafe_allow_html=True)

# Inițializează variabilele de sesiune dacă aplicația este deschisă pentru prima dată
if "messages" not in st.session_state:
    st.session_state.messages = []

if "recommended_books" not in st.session_state:
    st.session_state.recommended_books = []


# Funcție helper pentru a reseta conversația și recomandările curente
def clear_conversation():
    st.session_state.messages = []
    st.session_state.recommended_books = []


# Secțiunea sidebar conține butoane și lista de cărți recomandate
with st.sidebar:
    st.subheader("Opțiuni")
    if st.button("Șterge conversația"):
        clear_conversation()
        st.rerun()

    if st.session_state.recommended_books:
        st.markdown("### Cărți recomandate în sesiunea curentă")
        for book in st.session_state.recommended_books:
            st.markdown(f"- {book}")


# Afișează istoria conversației pe pagină
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])


# Creează câmpul de input unde utilizatorul poate pune întrebări sau cere recomandări
user_input = st.chat_input("Ex: Vreau o carte despre libertate și control social")

if user_input:
    # Adaugă mesajul utilizatorului în istoricul sesiunii
    st.session_state.messages.append({"role": "user", "content": user_input})

    with st.chat_message("user"):
        st.markdown(user_input)

    # Trimite istoricul conversației fără ultimul mesaj către funcția chat
    history_for_model = st.session_state.messages[:-1]

    with st.chat_message("assistant"):
        with st.spinner("Caut cea mai potrivită recomandare..."):
            result = chat(
                user_input=user_input,
                history=history_for_model,
                last_recommended_title=st.session_state.recommended_books[-1] if st.session_state.recommended_books else None,
                all_recommended=st.session_state.recommended_books
            )

        # Preia răspunsul generat de model
        assistant_text = result["answer"]

        if result["summary"]:
           assistant_text += f"\n\n📚 **Rezumat complet**\n{result['summary']}"

        st.markdown(assistant_text)

    # Adaugă răspunsul asistentului în istoric
    st.session_state.messages.append({"role": "assistant", "content": assistant_text})

    # Salvează titlul recomandat în sesiune doar dacă este nou

    if result["recommended_title"]:
        if result["recommended_title"] not in st.session_state.recommended_books:
            st.session_state.recommended_books.append(result["recommended_title"])