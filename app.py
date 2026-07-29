# import streamlit as st

# from chatbot.pdf_reader import read_pdf
# from chatbot.doc_reader import read_doc
# from chatbot.csv_reader import read_csv
# from chatbot.llm import ask_gemini
# from chatbot.prompts import create_prompt

# # ---------------- PAGE CONFIG ---------------- #

# st.set_page_config(
#     page_title="AI File Chatbot",
#     page_icon="🤖",
#     layout="wide"
# )

# # ---------------- UI ---------------- #

# st.title("🤖 AI File Chatbot")
# st.write("Upload a PDF, Word, or CSV file and ask questions about it.")

# uploaded_file = st.file_uploader(
#     "Upload File",
#     type=["pdf", "docx", "csv"]
# )

# text = ""

# if uploaded_file:

#     file_type = uploaded_file.name.split(".")[-1].lower()

#     if file_type == "pdf":
#         text = read_pdf(uploaded_file)
#         st.text_area("PDF Content", text, height=300)

#     elif file_type == "docx":
#         text = read_doc(uploaded_file)
#         st.text_area("Word Content", text, height=300)

#     elif file_type == "csv":
#         text, df = read_csv(uploaded_file)
#         st.dataframe(df)

#     st.success("✅ File Uploaded Successfully")

# else:
#     st.warning("Please upload a file.")

# question = st.text_input("Ask a question about the uploaded file")

# if st.button("Ask"):

#     if not uploaded_file:
#         st.error("Please upload a file first.")

#     elif question == "":
#         st.error("Please enter a question.")

#     else:

#         prompt = create_prompt(text, question)

#         answer = ask_gemini(prompt)

#         st.subheader("Answer")

#         st.write(answer)
import streamlit as st

from chatbot.pdf_reader import read_pdf
from chatbot.doc_reader import read_doc
from chatbot.csv_reader import read_csv
from chatbot.llm import ask_gemini
from chatbot.prompts import create_prompt
from chatbot.chunker import split_text

st.set_page_config(
    page_title="AI File Chatbot",
    page_icon="🤖",
    layout="wide"
)

# Load CSS
with open("assets/style.css") as f:
    st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)
if "messages" not in st.session_state:
    st.session_state.messages = []
with st.sidebar:

    st.title("🤖 AI File Chatbot")

    st.divider()

    uploaded_file = st.file_uploader(
        "Upload File",
        type=["pdf","docx","csv"]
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

st.markdown(
"""
<div style='text-align:center;margin-top:20px;'>

<h3>👋 Welcome!</h3>

<p>
Upload a PDF, Word or CSV file and start asking questions.
</p>

</div>
""",
unsafe_allow_html=True)
st.markdown("### 💡 Try asking")

col1,col2=st.columns(2)

with col1:
    st.info("📄 Summarize this document")

    st.info("📝 Explain the main topic")

with col2:
    st.info("❓What are the key points?")

    st.info("💻 Give Java code examples")
text = ""

if uploaded_file:

    file_type = uploaded_file.name.split(".")[-1].lower()

    st.success(f"""
📄 **File:** {uploaded_file.name}

📂 **Type:** {file_type.upper()}

📏 **Size:** {uploaded_file.size/1024:.2f} KB
""")

    if file_type == "pdf":
        text = read_pdf(uploaded_file)

    elif file_type == "docx":
        text = read_doc(uploaded_file)

    elif file_type == "csv":
        text, df = read_csv(uploaded_file)

        st.dataframe(df, use_container_width=True)

    # Create chunks
chunks = split_text(text)

with st.expander("📖 Preview Document"):

    if file_type != "csv":
        st.text_area(
            "Document",
            text,
            height=250
        )
st.success(f"✅ Total Chunks: {len(chunks)}")

with st.expander("🧩 View Chunks"):
    for i, chunk in enumerate(chunks):
        st.markdown(f"### Chunk {i+1}")
        st.write(chunk)
        
for message in st.session_state.messages:

    with st.chat_message(message["role"]):

        st.markdown(message["content"])
question = st.chat_input("Ask anything about the uploaded file...")
if question:

    st.session_state.messages.append(
        {
            "role": "user",
            "content": question
        }
    )

    with st.chat_message("user", avatar="👨‍💻"):
        st.markdown(question)

    prompt = create_prompt(text, question)

    with st.chat_message("assistant", avatar="🤖"):

        with st.spinner("Thinking..."):

            answer = ask_gemini(prompt)

            st.markdown(f"""
<div class="ai-message">

{answer}

</div>
""",
unsafe_allow_html=True)

    st.session_state.messages.append(
        {
            "role": "assistant",
            "content": answer
        }
    )
st.divider()

st.caption("🚀 Built with Streamlit + Google Gemini | Created by Nikhil Patel")