def create_prompt(document, question):

    return f"""
You are an AI Study Assistant.

Answer ONLY from the uploaded document.

If the answer is not present,
reply:

"I couldn't find that information in the uploaded document."

Document:

{document}

Question:

{question}
"""