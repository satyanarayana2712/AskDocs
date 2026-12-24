"""Tests for cloud config (Render DATABASE_URL) and automatic Ollama/Gemini routing."""
import sys
import types
from unittest.mock import MagicMock, patch

from app import text2sql
from app.config import Settings
from streamlit_app.config import get_api_base


SAMPLE_COLUMNS = [
    {"column_name": "region", "dtype": "string", "quality_score": 95},
    {"column_name": "sales", "dtype": "float", "quality_score": 90},
]


def test_render_database_url_normalization():
    """Render postgres:// URLs with sslmode must be normalized for sync & asyncpg."""
    cfg = Settings(
        _env_file=None,
        DATABASE_URL="postgres://user:pass@dpg-host.render.com/askdoc?sslmode=require",
    )
    assert cfg.DATABASE_URL_SYNC == "postgresql://user:pass@dpg-host.render.com/askdoc?sslmode=require"
    assert cfg.DATABASE_URL_ASYNC == "postgresql+asyncpg://user:pass@dpg-host.render.com/askdoc?ssl=require"


def test_auto_provider_prefers_ollama_on_localhost(monkeypatch):
    """On localhost, auto mode should choose Ollama even if GEMINI_API_KEY is set."""
    monkeypatch.delenv("RENDER", raising=False)
    monkeypatch.delenv("RAILWAY_ENVIRONMENT", raising=False)
    monkeypatch.delenv("FLY_APP_NAME", raising=False)
    monkeypatch.delenv("STREAMLIT_SHARING_MODE", raising=False)

    cfg = Settings(
        _env_file=None,
        LLM_PROVIDER="auto",
        OLLAMA_BASE_URL="http://localhost:11434",
        GEMINI_API_KEY="fake-key",
    )
    assert cfg.is_cloud_environment is False
    assert cfg.active_llm_provider == "ollama"


def test_auto_provider_prefers_gemini_on_render(monkeypatch):
    """On Render with GEMINI_API_KEY, auto mode should choose Gemini directly."""
    monkeypatch.setenv("RENDER", "true")

    cfg = Settings(
        _env_file=None,
        LLM_PROVIDER="auto",
        OLLAMA_BASE_URL="http://localhost:11434",
        GEMINI_API_KEY="fake-key",
    )
    assert cfg.is_cloud_environment is True
    assert cfg.active_llm_provider == "gemini"


def test_generate_sql_calls_ollama_on_localhost(monkeypatch):
    """Localhost mode should call Ollama and skip Gemini when Ollama succeeds."""
    monkeypatch.delenv("RENDER", raising=False)
    local_cfg = Settings(
        _env_file=None,
        LLM_PROVIDER="auto",
        OLLAMA_BASE_URL="http://localhost:11434",
        GEMINI_API_KEY="fake-key",
    )
    with patch.object(text2sql, "settings", local_cfg), \
         patch.object(text2sql, "query_ollama", return_value="SELECT region, SUM(sales) FROM orders GROUP BY region") as mock_ollama, \
         patch.object(text2sql, "query_gemini") as mock_gemini:
        sql, used_llm = text2sql.generate_sql("total sales by region", "orders", SAMPLE_COLUMNS)
        assert used_llm is True
        assert "SELECT" in sql.upper()
        mock_ollama.assert_called_once()
        mock_gemini.assert_not_called()


def test_generate_sql_calls_gemini_directly_on_cloud(monkeypatch):
    """Cloud mode should call Gemini directly without attempting localhost Ollama."""
    monkeypatch.setenv("RENDER", "true")
    cloud_cfg = Settings(
        _env_file=None,
        LLM_PROVIDER="auto",
        OLLAMA_BASE_URL="http://localhost:11434",
        GEMINI_API_KEY="fake-key",
        GEMINI_MODEL="gemini-helium",
    )
    with patch.object(text2sql, "settings", cloud_cfg), \
         patch.object(text2sql, "query_ollama") as mock_ollama, \
         patch.object(text2sql, "query_gemini", return_value="```sql\nSELECT SUM(sales) FROM orders;\n```") as mock_gemini:
        sql, used_llm = text2sql.generate_sql("total sales", "orders", SAMPLE_COLUMNS)
        assert used_llm is True
        assert sql == "SELECT SUM(sales) FROM orders"
        mock_ollama.assert_not_called()
        mock_gemini.assert_called_once()


def test_generate_sql_falls_back_to_gemini_if_local_ollama_down(monkeypatch):
    """If local Ollama fails and GEMINI_API_KEY exists, fall back to Gemini."""
    monkeypatch.delenv("RENDER", raising=False)
    local_cfg = Settings(
        _env_file=None,
        LLM_PROVIDER="auto",
        OLLAMA_BASE_URL="http://localhost:11434",
        GEMINI_API_KEY="fake-key",
    )
    with patch.object(text2sql, "settings", local_cfg), \
         patch.object(text2sql, "query_ollama", side_effect=ConnectionError("refused")), \
         patch.object(text2sql, "query_gemini", return_value="SELECT COUNT(*) FROM orders") as mock_gemini:
        sql, used_llm = text2sql.generate_sql("how many rows", "orders", SAMPLE_COLUMNS)
        assert used_llm is True
        assert sql == "SELECT COUNT(*) FROM orders"
        mock_gemini.assert_called_once()


def test_query_gemini_uses_interactions_api():
    """query_gemini should use google.genai Client.interactions.create with store=False."""
    mock_interaction = MagicMock()
    mock_interaction.output_text = "SELECT * FROM orders LIMIT 5;"

    mock_client = MagicMock()
    mock_client.interactions.create.return_value = mock_interaction

    fake_genai = types.SimpleNamespace(Client=MagicMock(return_value=mock_client))
    fake_google = types.SimpleNamespace(genai=fake_genai)

    with patch.dict(sys.modules, {"google": fake_google, "google.genai": fake_genai}):
        out = text2sql.query_gemini("prompt", model="gemini-helium", api_key="test-key", timeout=30)

    assert out == "SELECT * FROM orders LIMIT 5;"
    fake_genai.Client.assert_called_once_with(
        api_key="test-key",
        http_options={
            "timeout": 30000,
            "retry_options": {"attempts": 1},
        },
    )
    mock_client.interactions.create.assert_called_once_with(
        model="gemini-helium",
        input="prompt",
        store=False,
        timeout=30.0,
    )


def test_query_gemini_falls_back_across_models_on_503():
    """When primary model returns 503, query_gemini should automatically try fallback models."""
    mock_ok = MagicMock()
    mock_ok.output_text = "SELECT customer_id FROM telco_customer_churn LIMIT 10;"

    mock_client = MagicMock()
    mock_client.interactions.create.side_effect = [
        RuntimeError("503 service_unavailable"),
        mock_ok,
    ]
    fake_genai = types.SimpleNamespace(Client=MagicMock(return_value=mock_client))
    fake_google = types.SimpleNamespace(genai=fake_genai)

    cfg = Settings(
        _env_file=None,
        GEMINI_API_KEY="test-key",
        GEMINI_MODEL="gemini-3.5-flash-lite",
        GEMINI_FALLBACK_MODELS="gemini-3.1-flash-lite,gemini-4-hydrogen",
        GEMINI_TIMEOUT=20,
    )
    with patch.object(text2sql, "settings", cfg), \
         patch.dict(sys.modules, {"google": fake_google, "google.genai": fake_genai}):
        out = text2sql.query_gemini("prompt")

    assert out == "SELECT customer_id FROM telco_customer_churn LIMIT 10;"
    called_models = [c.kwargs["model"] for c in mock_client.interactions.create.call_args_list]
    assert called_models == ["gemini-3.5-flash-lite", "gemini-3.1-flash-lite"]


def test_streamlit_get_api_base_strips_slash(monkeypatch):
    """get_api_base should prefer env var when no secret is set and trim trailing slash."""
    monkeypatch.setenv("API_BASE", "https://askdoc-api.onrender.com/")
    with patch("streamlit_app.config.st") as mock_st:
        mock_st.secrets.get.return_value = None
        assert get_api_base() == "https://askdoc-api.onrender.com"
