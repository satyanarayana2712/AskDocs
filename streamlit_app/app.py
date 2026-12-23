"""Streamlit UI for AskDoc - Data Ingestion & Query pages."""
import sys
from pathlib import Path

# Ensure the project root (parent of streamlit_app/) is on sys.path so that
# `streamlit_app.pages` resolves correctly when Streamlit runs this script.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import streamlit as st

# Page configuration
st.set_page_config(
    page_title="AskDoc - AI Data Quality & Query",
    page_icon="📊",
    layout="wide",
)

# Navigation
st.sidebar.title("📊 AskDoc")
page = st.sidebar.radio(
    "Navigate",
    ["1️⃣ Ingest & Quality", "2️⃣ Ask (Text-to-SQL)"],
)

if page.startswith("1️⃣"):
    from streamlit_app.pages import ingest
    ingest.show()
else:
    from streamlit_app.pages import ask
    ask.show()