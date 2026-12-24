"""Streamlit page: Data Ingestion & Quality Dashboard."""
import streamlit as st
import pandas as pd
import requests
import plotly.express as px
import plotly.graph_objects as go
from datetime import datetime

from streamlit_app.config import get_api_base

API_BASE = get_api_base()


def show():
    st.title("📥 Data Ingestion & Quality")
    st.markdown("Upload a CSV or JSON file. AskDoc will profile, clean, and score its quality.")

    # File uploader
    uploaded_file = st.file_uploader(
        "Choose a CSV or JSON file",
        type=["csv", "json"],
        help="Upload your dataset for ingestion and quality profiling",
    )

    table_name = st.text_input(
        "Table name (optional)",
        placeholder="Leave blank to auto-generate from filename",
    )

    if uploaded_file is not None:
        if st.button("🚀 Ingest Data", type="primary"):
            with st.spinner("Processing your data..."):
                try:
                    files = {"file": (uploaded_file.name, uploaded_file.getvalue(), uploaded_file.type)}
                    data = {}
                    if table_name:
                        data["table_name"] = table_name

                    response = requests.post(f"{API_BASE}/ingest", files=files, data=data, timeout=120)

                    if response.status_code == 200:
                        result = response.json()
                        st.success(f"✅ Ingestion complete! Batch ID: {result['batch_id']}")

                        # Summary metrics
                        col1, col2, col3, col4 = st.columns(4)
                        with col1:
                            st.metric("Total Rows", result["rows_total"])
                        with col2:
                            st.metric("Clean Rows", result["rows_clean"])
                        with col3:
                            st.metric("Repaired", result["rows_repaired"])
                        with col4:
                            st.metric("Quarantined", result["rows_quarantined"])

                        # Quality summary
                        st.subheader("📊 Column Quality Scores")
                        qs = result.get("quality_summary", {}).get("columns", [])
                        if qs:
                            qdf = pd.DataFrame(qs)
                            st.dataframe(qdf, use_container_width=True)

                            # Bar chart of quality scores
                            fig = px.bar(
                                qdf,
                                x="column_name",
                                y="quality_score",
                                color="quality_score",
                                color_continuous_scale="RdYlGn",
                                range_color=[0, 100],
                                title="Quality Score by Column",
                            )
                            st.plotly_chart(fig, use_container_width=True)

                        # Quarantine preview
                        qp = result.get("quarantined_preview", [])
                        if qp:
                            st.subheader("⚠️ Quarantined Rows (Preview)")
                            st.dataframe(pd.DataFrame(qp), use_container_width=True)

                        st.session_state["last_batch"] = result
                    else:
                        body = response.text.strip() or "(empty response body — backend may be restarting or out of memory)"
                        st.error(f"Ingestion failed (HTTP {response.status_code}): {body}")

                except Exception as e:
                    st.error(f"Error: {str(e)}")

    # Show last batch if available
    if "last_batch" in st.session_state:
        st.divider()
        st.subheader("Last Ingestion Result")
        st.json(st.session_state["last_batch"])


if __name__ == "__main__":
    show()