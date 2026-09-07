
# agents/llm_client.py
#
# LLM backend for the case-note writer and
# the routing agent.
#
# This used to run entirely on a local
# Ollama model (gemma2:2b), with a fallback
# to Groq Cloud added afterward for when
# Ollama was unreachable. Live-testing the
# routing agent against a genuine return-
# abuse case showed the local model
# repeatedly failing on the primary job it
# had, not just being unavailable: 3 of 4
# identical runs silenced a case with an 89%
# return rate against a 6% baseline, because
# the model read the checkout layer's APPROVE
# as "nothing to do" and ignored the account
# layer's signal sitting in the same prompt.
# A fallback path does not fix a model that
# is reachable but wrong.
#
# Groq is the only active backend below. The
# Ollama call is commented out rather than
# deleted, in case a fully local, offline
# setup is wanted again later.
#
# from ollama import chat as ollama_chat
#
# def chat(model="gemma2:2b", messages=None):
#     return ollama_chat(model=model, messages=messages)

import os

import requests

GROQ_API_URL = "https://api.groq.com/openai/v1/chat/completions"

# Overridable per deployment via GROQ_MODEL.
# gpt-oss-20b is Groq's own choice here, kept
# as the default rather than replaced with a
# different opinion - it is their account,
# their quota, their evaluation of which
# hosted model suits this job.
DEFAULT_MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-20b")


def _groq_api_key():

    api_key = os.environ.get("GROQ_API_KEY")

    if api_key:
        return api_key

    # ui/app.py already mirrors Streamlit Cloud's
    # secrets into os.environ before anything
    # else runs, so this normally never triggers.
    # Kept as a direct fallback for any entry
    # point (a CLI script, a test) that imports
    # this module without going through the UI.
    try:
        import streamlit as st
        if "GROQ_API_KEY" in st.secrets:
            return st.secrets["GROQ_API_KEY"]
    except Exception:
        pass

    return None


def chat(model=None, messages=None):

    """Same return shape as ollama's chat() -
    {"message": {"content": ...}} - so neither
    call site needed to change beyond the
    import line."""

    api_key = _groq_api_key()

    if not api_key:
        raise RuntimeError(
            "GROQ_API_KEY is not set (checked the "
            "environment and, where available, "
            "Streamlit secrets)."
        )

    response = requests.post(
        GROQ_API_URL,
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json"
        },
        json={
            "model": model or DEFAULT_MODEL,
            "messages": messages
        },
        timeout=30
    )

    if not response.ok:
        raise RuntimeError(
            f"Groq API error ({response.status_code}): "
            f"{response.text}"
        )

    return {
        "message": {
            "content":
                response.json()["choices"][0]
                ["message"]["content"]
        }
    }
