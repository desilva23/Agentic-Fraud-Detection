import os
import requests
from ollama import chat as ollama_chat

def chat_with_fallback(model: str, messages: list, groq_model: str = "llama-3.1-8b-instant") -> dict:
    """
    Tries to use the local Ollama instance. If it fails, falls back to GroqCloud API.
    Returns a dict in the same format as ollama.chat: {"message": {"content": "..."}}
    """
    try:
        response = ollama_chat(
            model=model,
            messages=messages
        )
        return response
    except Exception as e:
        groq_api_key = os.environ.get("GROQ_API_KEY")
        try:
            import streamlit as st
            if not groq_api_key and "GROQ_API_KEY" in st.secrets:
                groq_api_key = st.secrets["GROQ_API_KEY"]
        except Exception:
            pass

        if not groq_api_key:
            raise RuntimeError(f"Ollama failed ({e}) and GROQ_API_KEY is not set in environment or Streamlit secrets.")
        
        headers = {
            "Authorization": f"Bearer {groq_api_key}",
            "Content-Type": "application/json"
        }
        payload = {
            "model": groq_model,
            "messages": messages
        }
        resp = requests.post(
            "https://api.groq.com/openai/v1/chat/completions",
            headers=headers,
            json=payload,
            timeout=30
        )
        if not resp.ok:
            raise RuntimeError(f"Groq API Error ({resp.status_code}): {resp.text}")
        
        content = resp.json()["choices"][0]["message"]["content"]
        
        return {"message": {"content": content}}
