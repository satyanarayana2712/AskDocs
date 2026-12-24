"""Shared configuration helpers for the Streamlit frontend."""
import os
import streamlit as st


def get_api_base() -> str:
    """Resolve FastAPI base URL from Streamlit secrets, environment, or localhost."""
    try:
        secret_url = st.secrets.get("API_BASE")
        if secret_url:
            return str(secret_url).strip().rstrip("/")
    except Exception:
        pass

    env_url = os.getenv("API_BASE")
    if env_url:
        return env_url.strip().rstrip("/")

    return "http://localhost:8000"
