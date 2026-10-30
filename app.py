import random
import re
import time
from collections import Counter
from datetime import datetime

import pandas as pd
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
    initial_sidebar_state="expanded",
)


# ---------------- CONSTANTS ---------------- #

THEMES = {
    "🌌 Midnight": {"bg1": "#0f172a", "bg2": "#1e1b4b", "a1": "#818cf8", "a2": "#f472b6"},
    "🌊 Deep Ocean": {"bg1": "#04121f", "bg2": "#06303f", "a1": "#38bdf8", "a2": "#34d399"},
    "🔥 Ember": {"bg1": "#1a0f0f", "bg2": "#2b1220", "a1": "#fb923c", "a2": "#f43f5e"},
    "🌲 Forest": {"bg1": "#08140f", "bg2": "#0f2a1f", "a1": "#4ade80", "a2": "#facc15"},
}

STYLE_HINTS = {
    "Balanced": "Answer clearly using only the document context.",
    "Concise": "Answer in at most 3 short sentences.",
    "Detailed": "Give a thorough, well-structured answer with explanations.",
    "Explain like I'm 5": "Explain in very simple words, like talking to a 5-year-old.",
    "Bullet points": "Answer using clear bullet points only.",
}

QUICK_ACTIONS = {
    "📝 Summarize": "Summarize this document in a clear, well-organized way.",
    "🔑 Key points": "What are the key points of this document?",
    "🧠 Quiz me": "Create 5 multiple-choice questions from this document, with answers at the end.",
    "📖 Glossary": "List the important terms in this document with short definitions.",
}

SURPRISE_QUESTIONS = [
    "What is the most surprising idea in this document?",
    "Explain the main topic using a simple real-world analogy.",
    "What questions does this document leave unanswered?",
    "Who would benefit most from reading this, and why?",
    "Give me a one-line tweet that captures this document.",
    "What are the main strengths and weaknesses of the ideas here?",
]

STOPWORDS = set(
    """a about above after again all also am an and any are as at be because been before being below
    between both but by can could did do does doing down during each few for from further had has have
    having he her here hers him his how i if in into is it its just me more most my no nor not now of
    off on once only or other our out over own same she should so some such than that the their them
    then there these they this those through to too under until up very was we were what when where
    which while who whom why will with would you your""".split()
)


# ---------------- SESSION STATE ---------------- #

DEFAULTS = {
    "messages": [],
    "chunks": None,
    "index": None,
    "text": "",
    "file_sig": None,
    "load_error": None,
    "pending": None,
    "uploader_key": 0,
    "theme": "🌌 Midnight",
    "style": "Balanced",
    "top_k": 4,
}
for key, value in DEFAULTS.items():
    if key not in st.session_state:
        st.session_state[key] = value


# ---------------- CALLBACKS ---------------- #

def reset_document():
    st.session_state.text = ""
    st.session_state.chunks = None
    st.session_state.index = None
    st.session_state.file_sig = None
    st.session_state.load_error = None
    st.session_state.messages = []
    st.session_state.pending = None


def remove_document():
    reset_document()
    st.session_state.uploader_key += 1  # forces a fresh, empty uploader


def clear_chat():
    st.session_state.messages = []
    st.session_state.pending = None


def ask(question):
    st.session_state.pending = question


def surprise_me():
    st.session_state.pending = random.choice(SURPRISE_QUESTIONS)


def set_feedback(i, value):
    current = st.session_state.messages[i].get("feedback")
    st.session_state.messages[i]["feedback"] = None if current == value else value


def regenerate():
    msgs = st.session_state.messages
    if len(msgs) >= 2 and msgs[-1]["role"] == "assistant":
        question = msgs[-2]["content"]
        del msgs[-2:]
        st.session_state.pending = question


# ---------------- HELPERS ---------------- #

def build_css(theme):
    css = """
    @import url('https://fonts.googleapis.com/css2?family=Bricolage+Grotesque:wght@600;800&family=DM+Sans:wght@400;500;700&display=swap');

    html, body, [class*="css"], .stMarkdown, p, label {
        font-family: 'DM Sans', sans-serif;
    }
    .stApp {
        background: linear-gradient(160deg, __BG1__ 0%, __BG2__ 50%, __BG1__ 100%);
    }
    .hero-title {
        font-family: 'Bricolage Grotesque', sans-serif;
        text-align: center;
        font-size: 2.8rem;
        font-weight: 800;
        letter-spacing: -0.02em;
        background: linear-gradient(90deg, __A1__, __A2__);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0.1rem;
    }
    .hero-subtitle {
        text-align: center;
        color: #cbd5e1;
        font-size: 1.05rem;
        margin-bottom: 1.2rem;
    }
    .welcome-card {
        background: rgba(255,255,255,0.05);
        border: 1px dashed __A1__;
        border-radius: 18px;
        padding: 26px 20px;
        text-align: center;
        margin: 10px 0 20px 0;
    }
    .welcome-card h3 { color: #f8fafc; margin-bottom: 6px; }
    .welcome-card p  { color: #94a3b8; margin: 0; }
    .stat-card {
        background: rgba(255,255,255,0.05);
        border: 1px solid rgba(255,255,255,0.09);
        border-left: 4px solid __A1__;
        border-radius: 14px;
        padding: 14px 16px;
    }
    .stat-num { font-family: 'Bricolage Grotesque', sans-serif; font-size: 1.7rem; font-weight: 800; color: #f8fafc; }
    .stat-label { color: #94a3b8; font-size: 0.85rem; }
    .doc-pill {
        display: inline-block;
        background: rgba(255,255,255,0.07);
        border: 1px solid __A1__;
        color: #e2e8f0;
        border-radius: 999px;
        padding: 4px 14px;
        margin: 0 8px 10px 0;
        font-size: 0.85rem;
    }
    div[data-testid="stChatMessage"] {
        border-radius: 16px;
        padding: 10px 12px;
        background: rgba(255,255,255,0.03);
        border: 1px solid rgba(255,255,255,0.06);
        margin-bottom: 8px;
    }
    div[data-testid="stButton"] > button, div[data-testid="stDownloadButton"] > button {
        border-radius: 12px;
        border: 1px solid rgba(255,255,255,0.15);
        transition: all 0.15s ease;
    }
    div[data-testid="stButton"] > button:hover:not(:disabled) {
        border-color: __A1__;
        color: __A1__;
        transform: translateY(-1px);
    }
    div[data-testid="stExpander"] {
        border-radius: 14px !important;
        border: 1px solid rgba(255,255,255,0.08) !important;
    }
    div[data-testid="stChatInput"] textarea { border-radius: 14px !important; }
    section[data-testid="stSidebar"] {
        background: linear-gradient(180deg, __BG1__ 0%, __BG2__ 100%);
        border-right: 1px solid rgba(255,255,255,0.06);
    }
    .footer-caption { text-align: center; color: #64748b; font-size: 0.85rem; margin-top: 10px; }
    """
    for token, value in (
        ("__BG1__", theme["bg1"]),
        ("__BG2__", theme["bg2"]),
        ("__A1__", theme["a1"]),
        ("__A2__", theme["a2"]),
    ):
        css = css.replace(token, value)
    return f"<style>{css}</style>"


def typewriter(text):
    for token in re.split(r"(\s+)", text):
        yield token
        time.sleep(0.008)


def top_keywords(text, n=12):
    words = re.findall(r"[a-zA-Z]{4,}", text.lower())
    counts = Counter(w for w in words if w not in STOPWORDS)
    return counts.most_common(n)


def run_rag(question):
    chunks = st.session_state.chunks
    query_embedding = get_embedding(question)
    try:
        indices = search_index(st.session_state.index, query_embedding, st.session_state.top_k)
    except TypeError:  # your search_index may not accept a "k" argument
        indices = search_index(st.session_state.index, query_embedding)

    seen, valid = set(), []
    for i in list(indices):
        i = int(i)
        if 0 <= i < len(chunks) and i not in seen:
            seen.add(i)
            valid.append(i)

    sources = [(i + 1, chunks[i]) for i in valid]
    context = "\n\n".join(chunk for _, chunk in sources)
    styled_question = f"{STYLE_HINTS[st.session_state.style]}\n\nQuestion: {question}"
    prompt = create_prompt(context, styled_question)
    return ask_gemini(prompt), sources


def chat_as_markdown():
    lines = ["# AI File Chatbot — Conversation", ""]
    for m in st.session_state.messages:
        who = "You" if m["role"] == "user" else "AI"
        lines.append(f"**{who}** ({m.get('time', '')})\n\n{m['content']}\n")
    return "\n".join(lines)


def stat_card(number, label):
    return f"<div class='stat-card'><div class='stat-num'>{number}</div><div class='stat-label'>{label}</div></div>"


# ---------------- SIDEBAR ---------------- #

with st.sidebar:
    st.title("🤖 AI File Chatbot")
    st.divider()

    uploaded_file = st.file_uploader(
        "Upload File",
        type=["pdf", "docx"],
        key=f"uploader_{st.session_state.uploader_key}",
    )

    doc_ready = st.session_state.index is not None

    st.button(
        "🗑️ Remove document",
        on_click=remove_document,
        disabled=not (uploaded_file or doc_ready),
        use_container_width=True,
    )

    st.divider()
    st.write("### 🎛️ Settings")

    st.selectbox("🎨 Theme", list(THEMES), key="theme")
    st.selectbox("🗣️ Answer style", list(STYLE_HINTS), key="style")
    st.slider(
        "🔎 Chunks to search",
        1, 8,
        key="top_k",
        help="How many document chunks are sent to the AI for each question.",
    )

    st.divider()
    st.write("### 💬 Conversation")

    st.button(
        "🧹 Clear chat",
        on_click=clear_chat,
        disabled=not st.session_state.messages,
        use_container_width=True,
    )
    st.download_button(
        "⬇️ Download chat",
        data=chat_as_markdown(),
        file_name="chat_history.md",
        mime="text/markdown",
        disabled=not st.session_state.messages,
        use_container_width=True,
    )

    questions_asked = sum(m["role"] == "user" for m in st.session_state.messages)
    st.caption(f"Questions asked this session: {questions_asked}")

    st.divider()
    st.success("⚡ Powered by Victus")


# ---------------- THEME CSS ---------------- #

try:
    with open("assets/style.css") as f:
        st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)
except FileNotFoundError:
    pass  # style.css is optional

st.markdown(build_css(THEMES[st.session_state.theme]), unsafe_allow_html=True)


# ---------------- PROCESS FILE (only when the file changes) ---------------- #

if uploaded_file is not None:
    signature = f"{uploaded_file.name}:{uploaded_file.size}"

    if signature != st.session_state.file_sig:
        reset_document()
        st.session_state.file_sig = signature
        try:
            with st.status("Getting your document ready...", expanded=True) as status:
                ext = uploaded_file.name.split(".")[-1].lower()

                st.write("📖 Extracting text")
                if ext == "pdf":
                    text = read_pdf(uploaded_file)
                elif ext == "docx":
                    text = read_doc(uploaded_file)
                else:
                    text = ""

                if not text or not text.strip():
                    raise ValueError(
                        "No readable text found. Scanned PDFs need OCR before they can be searched."
                    )

                st.write("🧩 Splitting into chunks")
                chunks = split_text(text)

                st.write("🧠 Creating embeddings")
                embeddings = get_embeddings(chunks)

                st.write("🗂️ Building the search index")
                index = create_index(embeddings)

                status.update(label="Document ready — ask away!", state="complete", expanded=False)

            st.session_state.text = text
            st.session_state.chunks = chunks
            st.session_state.index = index
            st.toast("Document ready!", icon="✅")
        except Exception as e:
            st.session_state.load_error = str(e)

elif st.session_state.file_sig is not None:
    reset_document()  # the user clicked the "x" on the uploader

doc_ready = st.session_state.index is not None


# ---------------- HERO ---------------- #

st.markdown("<div class='hero-title'>🤖 AI File Chatbot</div>", unsafe_allow_html=True)
st.markdown(
    "<div class='hero-subtitle'>Chat with your documents, instantly.</div>",
    unsafe_allow_html=True,
)

if st.session_state.load_error:
    st.error(f"❌ Could not read this file. {st.session_state.load_error}")

if doc_ready and uploaded_file is not None:
    ext = uploaded_file.name.split(".")[-1].upper()
    st.markdown(
        f"<span class='doc-pill'>📄 {uploaded_file.name}</span>"
        f"<span class='doc-pill'>📂 {ext}</span>"
        f"<span class='doc-pill'>📏 {uploaded_file.size / 1024:.1f} KB</span>"
        f"<span class='doc-pill'>🧩 {len(st.session_state.chunks)} chunks</span>",
        unsafe_allow_html=True,
    )


# ---------------- TABS ---------------- #

tab_chat, tab_doc, tab_chunks, tab_insights = st.tabs(
    ["💬 Chat", "📖 Document", "🧩 Chunks", "📊 Insights"]
)


# ---- CHAT TAB ---- #
with tab_chat:
    if not doc_ready:
        st.markdown(
            """
            <div class='welcome-card'>
                <h3>👋 Welcome!</h3>
                <p>Upload a PDF or Word document in the sidebar, then ask it anything.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("##### 💡 Quick actions")
    cols = st.columns(len(QUICK_ACTIONS) + 1)
    for col, (label, prompt_text) in zip(cols, QUICK_ACTIONS.items()):
        col.button(
            label,
            key=f"qa_{label}",
            on_click=ask,
            args=(prompt_text,),
            disabled=not doc_ready,
            use_container_width=True,
        )
    cols[-1].button(
        "🎲 Surprise me",
        on_click=surprise_me,
        disabled=not doc_ready,
        use_container_width=True,
    )

    # ---- chat history ---- #
    messages = st.session_state.messages
    for i, msg in enumerate(messages):
        avatar = "👨‍💻" if msg["role"] == "user" else "🤖"
        with st.chat_message(msg["role"], avatar=avatar):
            st.markdown(msg["content"])
            st.caption(msg.get("time", ""))

            if msg["role"] == "assistant":
                if msg.get("sources"):
                    with st.expander(f"📚 Sources used ({len(msg['sources'])})"):
                        for number, chunk in msg["sources"]:
                            st.markdown(f"**Chunk {number}**")
                            st.write(chunk)

                b1, b2, b3, _ = st.columns([1, 1, 1.4, 6])
                b1.button(
                    "👍",
                    key=f"up_{i}",
                    on_click=set_feedback,
                    args=(i, "up"),
                    type="primary" if msg.get("feedback") == "up" else "secondary",
                )
                b2.button(
                    "👎",
                    key=f"down_{i}",
                    on_click=set_feedback,
                    args=(i, "down"),
                    type="primary" if msg.get("feedback") == "down" else "secondary",
                )
                if i == len(messages) - 1:
                    b3.button("🔄 Retry", key=f"regen_{i}", on_click=regenerate)


# ---------------- CHAT INPUT ---------------- #

typed_question = st.chat_input("Ask anything about the uploaded file...")
question = st.session_state.pending or typed_question
st.session_state.pending = None

if question:
    if not doc_ready:
        st.warning("⚠ Please upload a PDF or Word document first.")
    else:
        st.session_state.messages.append(
            {"role": "user", "content": question, "time": datetime.now().strftime("%H:%M")}
        )
        with tab_chat:
            with st.chat_message("user", avatar="👨‍💻"):
                st.markdown(question)

            with st.chat_message("assistant", avatar="🤖"):
                try:
                    with st.spinner("Thinking..."):
                        answer, sources = run_rag(question)
                    st.write_stream(typewriter(answer))
                except Exception as e:
                    answer, sources = f"⚠️ Something went wrong: {e}", []
                    st.error(answer)

        st.session_state.messages.append(
            {
                "role": "assistant",
                "content": answer,
                "sources": sources,
                "feedback": None,
                "time": datetime.now().strftime("%H:%M"),
            }
        )
        st.rerun()  # redraw so the new answer gets its source/feedback buttons


# ---- DOCUMENT TAB ---- #
with tab_doc:
    if doc_ready:
        st.text_area("Extracted text", st.session_state.text, height=380)
        st.download_button(
            "⬇️ Download extracted text",
            data=st.session_state.text,
            file_name="extracted_text.txt",
            mime="text/plain",
        )
    else:
        st.info("Upload a document to preview its text here.")


# ---- CHUNKS TAB ---- #
with tab_chunks:
    if doc_ready:
        st.success(f"✅ Total Chunks: {len(st.session_state.chunks)}")
        search_term = st.text_input("🔍 Filter chunks by keyword", key="chunk_filter")

        matches = [
            (i + 1, c)
            for i, c in enumerate(st.session_state.chunks)
            if search_term.lower() in c.lower()
        ]
        st.caption(f"Showing {min(len(matches), 50)} of {len(matches)} matching chunks")

        for number, chunk in matches[:50]:
            with st.expander(f"Chunk {number} — {chunk[:70].strip()}..."):
                st.write(chunk)
    else:
        st.info("Chunks will appear here after you upload a document.")


# ---- INSIGHTS TAB ---- #
with tab_insights:
    if doc_ready:
        text = st.session_state.text
        word_count = len(text.split())
        avg_chunk = int(sum(len(c) for c in st.session_state.chunks) / len(st.session_state.chunks))

        c1, c2, c3, c4 = st.columns(4)
        c1.markdown(stat_card(f"{word_count:,}", "words"), unsafe_allow_html=True)
        c2.markdown(stat_card(f"{len(text):,}", "characters"), unsafe_allow_html=True)
        c3.markdown(stat_card(f"{max(1, round(word_count / 200))} min", "reading time"), unsafe_allow_html=True)
        c4.markdown(stat_card(f"{avg_chunk:,}", "avg. chars per chunk"), unsafe_allow_html=True)

        st.markdown("##### 🔑 Most frequent keywords")
        keywords = top_keywords(text)
        if keywords:
            df = pd.DataFrame(keywords, columns=["keyword", "count"]).set_index("keyword")
            st.bar_chart(df)

            st.caption("Click a keyword to ask about it:")
            kw_cols = st.columns(min(6, len(keywords)))
            for idx, (word, _) in enumerate(keywords[:6]):
                kw_cols[idx].button(
                    word,
                    key=f"kw_{word}",
                    on_click=ask,
                    args=(f"Explain '{word}' as it is used in this document.",),
                    use_container_width=True,
                )
            st.caption("…then switch back to the 💬 Chat tab to see the answer.")
    else:
        st.info("Upload a document to see statistics and keywords.")


# ---------------- FOOTER ---------------- #

st.divider()
st.markdown(
    "<div class='footer-caption'>🚀 Built with Streamlit + Google Gemini(API) | Created by Nikhil Patel</div>",
    unsafe_allow_html=True,
)