import os
import streamlit as st
from dotenv import load_dotenv
from google import genai

load_dotenv()


def get_api_key():

    # Local development
    api_key = os.getenv("GOOGLE_API_KEY")

    if api_key:
        return api_key

    # Streamlit Cloud
    if "GOOGLE_API_KEY" in st.secrets:
        return st.secrets["GOOGLE_API_KEY"]

    return None


api_key = get_api_key()

if not api_key:
    raise ValueError(
        "GOOGLE_API_KEY is not configured."
    )


client = genai.Client(
    api_key=api_key
)


def ask_gemini(prompt):

    response = client.models.generate_content(
        model="gemini-2.5-flash",
        contents=prompt
    )

    return response.text