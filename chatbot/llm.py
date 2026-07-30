from chatbot.gemini_client import client

def ask_gemini(prompt):
    """
    Sends a prompt to Gemini and returns the generated response.
    """

    response = client.models.generate_content(
        model="gemini-2.5-flash",
        contents=prompt
    )

    return response.text