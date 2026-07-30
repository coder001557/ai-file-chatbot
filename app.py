import streamlit as st

from chatbot.pdf_reader import read_pdf
from chatbot.doc_reader import read_doc
from chatbot.csv_reader import read_csv
from chatbot.llm import ask_gemini
from chatbot.prompts import create_prompt
from chatbot.chunker import split_text
from chatbot.embeddings import get_embeddings, get_embedding
from chatbot.vector_store import create_index, search_index

st.set_page_config(
    page_title="AI File Chatbot",
    page_icon="🤖",
    layout="wide"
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

if "current_file" not in st.session_state:
    st.session_state.current_file = None

# ---------------- CSS ---------------- #

with open("assets/style.css") as f:
    st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)

# ---------------- SIDEBAR ---------------- #

with st.sidebar:

    st.title("🤖 AI File Chatbot")

    st.divider()

    uploaded_file = st.file_uploader(
        "Upload File",
        type=["pdf", "docx", "csv"]
    )

    st.divider()

    st.write("### Supported Files")
    st.write("📄 PDF")
    st.write("📝 DOCX")
    st.write("📊 CSV")

    st.divider()

    st.success("Powered by Gemini")

# ---------------- MAIN PAGE ---------------- #

st.markdown("<h1 class='title'>🤖 AI File Chatbot</h1>", unsafe_allow_html=True)

st.markdown("""
<div style='text-align:center;margin-top:20px;'>

<h3>👋 Welcome!</h3>

<p>
Upload a PDF, Word or CSV file and start asking questions.
</p>

</div>
""", unsafe_allow_html=True)

st.markdown("### 💡 Try asking")

col1, col2 = st.columns(2)

with col1:
    st.info("📄 Summarize this document")
    st.info("📝 Explain the main topic")

with col2:
    st.info("❓ What are the key points?")
    st.info("💻 Give Java code examples")

# ---------------- PROCESS FILE ---------------- #

if uploaded_file:

    # Process only if a new file is uploaded
    if st.session_state.current_file != uploaded_file.name:

        st.session_state.current_file = uploaded_file.name
        st.session_state.messages = []

        file_type = uploaded_file.name.split(".")[-1].lower()

        if file_type == "pdf":
            text = read_pdf(uploaded_file)

        elif file_type == "docx":
            text = read_doc(uploaded_file)

        elif file_type == "csv":
            text, df = read_csv(uploaded_file)

        else:
            text = ""

        st.session_state.text = text

        chunks = split_text(text)

        embeddings = get_embeddings(chunks)

        index = create_index(embeddings)

        st.session_state.chunks = chunks
        st.session_state.index = index

# ---------------- FILE INFO ---------------- #

if uploaded_file:

    file_type = uploaded_file.name.split(".")[-1].lower()

    st.success(f"""
📄 **File:** {uploaded_file.name}

📂 **Type:** {file_type.upper()}

📏 **Size:** {uploaded_file.size/1024:.2f} KB
""")

    if file_type == "csv":
        uploaded_file.seek(0)
        _, df = read_csv(uploaded_file)
        st.dataframe(df, use_container_width=True)

    with st.expander("📖 Preview Document"):

        if file_type != "csv":
            st.text_area(
                "Document",
                st.session_state.text,
                height=250
            )

    st.success(f"✅ Total Chunks: {len(st.session_state.chunks)}")

    with st.expander("🧩 View Chunks"):

        for i, chunk in enumerate(st.session_state.chunks):
            st.markdown(f"### Chunk {i+1}")
            st.write(chunk)

# ---------------- CHAT HISTORY ---------------- #

for message in st.session_state.messages:

    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# ---------------- CHAT INPUT ---------------- #

question = st.chat_input("Ask anything about the uploaded file...")

if question:

    if not uploaded_file:

        st.warning("⚠ Please upload a file first.")

    else:

        st.session_state.messages.append(
            {
                "role": "user",
                "content": question
            }
        )

        with st.chat_message("user", avatar="👨‍💻"):
            st.markdown(question)

        with st.chat_message("assistant", avatar="🤖"):

            with st.spinner("Thinking..."):

                query_embedding = get_embedding(question)

                indices = search_index(
                    st.session_state.index,
                    query_embedding
                )

                relevant_chunks = [
                    st.session_state.chunks[i]
                    for i in indices
                ]

                context = "\n\n".join(relevant_chunks)

                prompt = create_prompt(
                    context,
                    question
                )

                answer = ask_gemini(prompt)

                st.markdown(f"""
<div class="ai-message">

{answer}

</div>
""", unsafe_allow_html=True)

        st.session_state.messages.append(
            {
                "role": "assistant",
                "content": answer
            }
        )

st.divider()

st.caption("🚀 Built with Streamlit + Google Gemini | Created by Nikhil Patel")