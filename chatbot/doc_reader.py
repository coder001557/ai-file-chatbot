from docx import Document

def read_doc(uploaded_file):

    doc = Document(uploaded_file)

    text = "\n".join(
        para.text
        for para in doc.paragraphs
    )

    return text