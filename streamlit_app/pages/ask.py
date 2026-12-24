"""Streamlit page: Ask (Text-to-SQL Query)."""
import streamlit as st
import pandas as pd
import requests

from streamlit_app.config import get_api_base

API_BASE = get_api_base()

def show():
    st.title("🤖 AskDoc — Natural Language Query")
    st.markdown("Ask questions about your data in plain English. The AI will securely generate and execute read-only SQL.")

    # Get available tables
    try:
        tables_response = requests.get(f"{API_BASE}/ingest/tables", timeout=10)
        if tables_response.status_code == 200:
            tables = tables_response.json().get("tables", [])
        else:
            tables = []
    except Exception:
        tables = []

    if not tables:
        st.warning("No tables found. Please ingest data first in the Ingest & Quality page.")
        return

    table_names = [t["table_name"] for t in tables]

    # Table selector
    selected_table = st.selectbox("Select table", table_names, index=0)

    # Get columns for the selected table
    try:
        cols_response = requests.get(f"{API_BASE}/ingest/tables/{selected_table}/columns", timeout=10)
        if cols_response.status_code == 200:
            columns = cols_response.json().get("columns", [])
        else:
            columns = []
    except Exception:
        columns = []

    # Question input
    question = st.text_area(
        "Your question",
        placeholder="e.g., What is total sales by region?",
        height=100,
    )

    if st.button("🔍 Ask", type="primary"):
        if not question.strip():
            st.error("Please enter a question")
            return

        with st.spinner("Generating SQL and querying..."):
            try:
                response = requests.post(
                    f"{API_BASE}/ask",
                    json={"question": question, "table_name": selected_table},
                    timeout=120,
                )

                if response.status_code == 200:
                    result = response.json()

                    # Display results
                    st.subheader("📋 Results")

                    # Trust score display
                    col1, col2 = st.columns(2)
                    with col1:
                        trust_score = result.get("trust_score", 0)
                        trust_level = result.get("trust_level", "low")
                        color = "green" if trust_level == "high" else ("orange" if trust_level == "medium" else "red")
                        st.metric("Trust Score", f"{trust_score}/100")
                        st.markdown(f"**Trust Level:** :{color}[{trust_level.upper()}]")

                    with col2:
                        st.metric("Rows Returned", result.get("row_count", 0))

                    # Warnings
                    warnings = result.get("warnings", [])
                    if warnings:
                        st.subheader("⚠️ Warnings")
                        for w in warnings:
                            st.warning(w)

                    # SQL
                    st.subheader("🧾 Generated SQL")
                    provider = result.get("llm_provider")
                    if provider:
                        st.caption(f"SQL generator: **{provider.upper()}**" + (" (AI)" if result.get("llm_used") else " (fallback)"))
                    st.code(result.get("sql", ""), language="sql")

                    # Answer table
                    answer = result.get("answer", [])
                    if answer:
                        st.subheader("📊 Answer")
                        df = pd.DataFrame(answer)
                        st.dataframe(df, use_container_width=True)

                        # Download button
                        csv = df.to_csv(index=False)
                        st.download_button(
                            label="💾 Download CSV",
                            data=csv,
                            file_name="askdoc_results.csv",
                            mime="text/csv",
                        )
                    else:
                        st.info("Query returned no results.")

                    # Columns used
                    columns_used = result.get("columns_used", [])
                    if columns_used:
                        st.caption(f"Columns used: {', '.join(columns_used)}")
                else:
                    body = response.text.strip() or "(empty response body — backend may be restarting or out of memory)"
                    st.error(f"Query failed (HTTP {response.status_code}): {body}")

            except Exception as e:
                st.error(f"Error: {str(e)}")

    # Show column info
    if columns:
        with st.expander("📋 Table Schema & Quality"):
            col_df = pd.DataFrame(columns)
            st.dataframe(col_df, use_container_width=True)


if __name__ == "__main__":
    show()
