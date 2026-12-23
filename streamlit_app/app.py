"""Streamlit UI for AskDoc - Data Ingestion & Query pages."""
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