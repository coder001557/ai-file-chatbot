import streamlit as st

from chatbot.pdf_reader import read_pdf
from chatbot.doc_reader import read_doc
from chatbot.llm import ask_gemini
from chatbot.prompts import create_prompt
from chatbot.chunker import split_text
from chatbot.embeddings import get_embeddings, get_embedding
from chatbot.vector_store import create_index, search_index


# ---------------- PAGE CONFIG ---------------- #

st.set_page_config(
    page_title="AI File Chatbot",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ---------------- SESSION STATE ---------------- #

if "messages" not in st.session_state:
    st.session_state.messages = []

if "chunks" not in st.session_state:
    st.session_state.chunks = None

if "index" not in st.session_state:
    st.session_state.index = None

if "text" not in st.session_state:
    st.session_state.text = ""


# ---------------- CSS ---------------- #

with open("assets/style.css") as f:
    st.markdown(
        f"<style>{f.read()}</style>",
        unsafe_allow_html=True
    )

# Extra inline styling layer (kept separate so assets/style.css remains the
# single source of truth — this just adds polish on top of it).
st.markdown(
    """
    <style>
    /* ---- App background ---- */
    .stApp {
        background: linear-gradient(160deg, #0f172a 0%, #1e1b4b 45%, #0f172a 100%);
    }

    /* ---- Hero title ---- */
    .hero-title {
        text-align: center;
        font-size: 2.6rem;
        font-weight: 800;
        background: linear-gradient(90deg, #818cf8, #c084fc, #f472b6);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0.2rem;
    }

    .hero-subtitle {
        text-align: center;
        color: #cbd5e1;
        font-size: 1.05rem;
        margin-bottom: 1.5rem;
    }

    /* ---- Welcome card ---- */
    .welcome-card {
        background: rgba(255, 255, 255, 0.05);
        border: 1px solid rgba(255, 255, 255, 0.08);
        border-radius: 18px;
        padding: 28px 20px;
        text-align: center;
        margin: 10px 0 28px 0;
        backdrop-filter: blur(6px);
    }

    .welcome-card h3 {
        color: #f8fafc;
        margin-bottom: 6px;
    }

    .welcome-card p {
        color: #94a3b8;
        margin: 0;
    }

    /* ---- Suggestion chips ---- */
    div[data-testid="stAlert"] {
        border-radius: 14px !important;
        border: 1px solid rgba(129, 140, 248, 0.25) !important;
        background: rgba(129, 140, 248, 0.08) !important;
    }

    /* ---- File info card ---- */
    div[data-testid="stSuccess"] {
        border-radius: 14px !important;
        border: 1px solid rgba(52, 211, 153, 0.3) !important;
    }

    /* ---- Chat bubbles ---- */
    .ai-message {
        background: rgba(129, 140, 248, 0.1);
        border: 1px solid rgba(129, 140, 248, 0.25);
        border-radius: 16px;
        padding: 14px 18px;
        color: #e2e8f0;
        line-height: 1.55;
    }

    div[data-testid="stChatMessage"] {
        border-radius: 16px;
        padding: 6px 4px;
    }

    /* ---- Sidebar ---- */
    section[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #111827 0%, #1e1b4b 100%);
        border-right: 1px solid rgba(255, 255, 255, 0.06);
    }

    section[data-testid="stSidebar"] h1 {
        color: #f8fafc;
    }

    /* ---- Expanders ---- */
    div[data-testid="stExpander"] {
        border-radius: 14px !important;
        border: 1px solid rgba(255, 255, 255, 0.08) !important;
    }

    /* ---- Chat input ---- */
    div[data-testid="stChatInput"] textarea {
        border-radius: 14px !important;
    }

    /* ---- Footer ---- */
    .footer-caption {
        text-align: center;
        color: #64748b;
        font-size: 0.85rem;
        margin-top: 10px;
    }
    </style>
    """,
    unsafe_allow_html=True
)


# ---------------- SIDEBAR ---------------- #

with st.sidebar:

    st.title("🤖 AI File Chatbot")

    st.divider()

    uploaded_file = st.file_uploader(
        "Upload File",
        type=["pdf", "docx"]
    )

    st.divider()

    st.write("### 📁 Supported Files")

    st.write("📄 PDF")

    st.write("📝 Word Document")

    st.divider()

    st.success("⚡ Powered by Victus")


# ---------------- MAIN PAGE ---------------- #

st.markdown(
    "<div class='hero-title'>🤖 AI File Chatbot</div>",
    unsafe_allow_html=True
)

st.markdown(
    "<div class='hero-subtitle'>Chat with your documents, instantly.</div>",
    unsafe_allow_html=True
)

st.markdown(
    """
    <div class='welcome-card'>
        <h3>👋 Welcome!</h3>
        <p>Upload a PDF or Word document and start asking questions.</p>
    </div>
    """,
    unsafe_allow_html=True
)


# ---------------- SUGGESTIONS ---------------- #

st.markdown("### 💡 Try asking")

col1, col2 = st.columns(2)

with col1:

    st.info("📄 Summarize this document")

    st.info("📝 Explain the main topic")


with col2:

    st.info("❓ What are the key points?")

    st.info("💻 Give examples from the document")


# ---------------- PROCESS FILE ---------------- #

if uploaded_file:

    file_type = uploaded_file.name.split(".")[-1].lower()

    # Read PDF
    if file_type == "pdf":

        text = read_pdf(uploaded_file)

    # Read Word document
    elif file_type == "docx":

        text = read_doc(uploaded_file)

    else:

        text = ""

    # Save extracted text
    st.session_state.text = text

    # ---------------- CHUNKING ---------------- #

    chunks = split_text(text)

    # ---------------- EMBEDDINGS ---------------- #

    embeddings = get_embeddings(chunks)

    # ---------------- FAISS INDEX ---------------- #

    index = create_index(embeddings)

    st.session_state.chunks = chunks

    st.session_state.index = index


# ---------------- FILE INFO ---------------- #

if uploaded_file:

    file_type = uploaded_file.name.split(".")[-1].lower()

    st.success(
        f"""
📄 **File:** {uploaded_file.name}

📂 **Type:** {file_type.upper()}

📏 **Size:** {uploaded_file.size / 1024:.2f} KB
"""
    )


    # ---------------- DOCUMENT PREVIEW ---------------- #

    with st.expander("📖 Preview Document"):

        st.text_area(
            "Document",
            st.session_state.text,
            height=250
        )


    # ---------------- CHUNKS ---------------- #

    if st.session_state.chunks is not None:

        st.success(
            f"✅ Total Chunks: {len(st.session_state.chunks)}"
        )

        with st.expander("🧩 View Chunks"):

            for i, chunk in enumerate(
                st.session_state.chunks
            ):

                st.markdown(
                    f"### Chunk {i + 1}"
                )

                st.write(chunk)


# ---------------- CHAT HISTORY ---------------- #

for message in st.session_state.messages:

    with st.chat_message(message["role"]):

        st.markdown(message["content"])


# ---------------- CHAT INPUT ---------------- #

question = st.chat_input(
    "Ask anything about the uploaded file..."
)


if question:

    if not uploaded_file:

        st.warning(
            "⚠ Please upload a PDF or Word document first."
        )

    else:

        # Save user message
        st.session_state.messages.append(
            {
                "role": "user",
                "content": question
            }
        )


        # Display user message
        with st.chat_message(
            "user",
            avatar="👨‍💻"
        ):

            st.markdown(question)


        # ---------------- RAG ---------------- #

        with st.chat_message(
            "assistant",
            avatar="🤖"
        ):

            with st.spinner("Thinking..."):

                # Create embedding for question
                query_embedding = get_embedding(
                    question
                )


                # Search FAISS
                indices = search_index(
                    st.session_state.index,
                    query_embedding
                )


                # Get relevant chunks
                relevant_chunks = [
                    st.session_state.chunks[i]
                    for i in indices
                ]


                # Combine chunks
                context = "\n\n".join(
                    relevant_chunks
                )


                # Create prompt
                prompt = create_prompt(
                    context,
                    question
                )


                # Ask Gemini
                answer = ask_gemini(
                    prompt
                )


                # Display answer
                st.markdown(
                    f"""
                    <div class="ai-message">

                    {answer}

                    </div>
                    """,
                    unsafe_allow_html=True
                )


        # Save assistant message
        st.session_state.messages.append(
            {
                "role": "assistant",
                "content": answer
            }
        )


# ---------------- FOOTER ---------------- #

st.divider()

st.markdown(
    "<div class='footer-caption'>🚀 Built with Streamlit + Google Gemini(API) | Created by Nikhil Patel</div>",
    unsafe_allow_html=True
)