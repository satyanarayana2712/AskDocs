# AskDoc — AI-Powered Data Quality & Query Engine

AskDoc is an intelligent system that ingests messy raw data, profiles it for quality, allows users to query it using plain English, and enforces defensive AI constraints.

## Table of Contents

- [Architecture](#architecture)
- [Roadmap & Milestones](#roadmap--milestones)
- [Quick Start](#quick-start)
- [Architecture Diagram](#architecture-diagram)
- [Setup Instructions](#setup-instructions)
- [Environment Variables](#environment-variables)
- [API Endpoints](#api-endpoints)
- [ML Pipeline](#ml-pipeline)
- [Streamlit UI](#streamlit-ui)
- [Docker Deployment](#docker-deployment)
- [Testing](#testing)
- [Example Questions for Interviews](#example-questions-for-interviews)
- [Interview Talking Points](#interview-talking-points)

## Architecture

```text
CSV / JSON ─────► FastAPI (POST /ingest) ──► Database (Postgres)
                                   │
                                   ▼
                            AI/ML DataDoctor
                  (Profiler, Drift Detector, Healer,
                   Anomaly Detector, Quality Scorer)
                                   │
                                   ▼
                            Text-to-SQL (Ollama + SQLGuard)
                                   │
                                   ▼
                         Streamlit UI (Demo)
```

## Roadmap & Milestones

### Milestone 1: Foundation (Dec 23)

- [x] Set up Project structure, Git repo, and `CLAUDE.md`
- [x] Database setup (Postgres + SQLAlchemy + `alembic` migrations)
- [x] API skeleton (FastAPI)
- [x] Ingestion endpoint (`POST /ingest`) with basic profiling

### Milestone 2: Data Doctor (Dec 24)

- [x] Drift detection (schema, distribution shift)
- [x] Healing logic (deduplication, date/number formatting, imputation)
- [x] Anomaly detection (Isolation Forest) & Quarantine system

### Milestone 3: AI Query Flow (Dec 25)

- [x] Catalog service (for LLM context)
- [x] Ollama integration (Local LLM for SQL generation)
- [x] SQLGuard (sqlglot for read-only validation)

### Milestone 4: Trust Scoring & UI (Dec 26)

- [x] Quality-aware trust scoring system
- [x] Streamlit dashboard (Ingest view & Ask view)

### Milestone 5: Testing & Packaging (Dec 27-28)

- [x] Unit/Integration tests
- [x] Dockerize project
- [x] Documentation (README.md) & Demo recording

## Design Rules

- **No silent coercion**: All raw data read as strings.
- **Quarantine, don't drop**: Always maintain an audit trail of rejected rows.
- **Defensive AI**: Read-only SQL connections + query parsing guard.
- **Trust = minimum(column quality scores)**.

## Quick Start

### Prerequisites

- Python 3.11+
- PostgreSQL 18.3 running locally
- Ollama installed with `gemma4:latest` model

### Installation

1. **Clone the repo** (or use as-is):
   ```bash
   git clone https://github.com/satyanarayana2712/AskDocs.git
   cd AskDoc
   ```

2. **Create a virtual environment**:
   ```bash
   python -m venv venv
   venv\Scripts\activate  # Windows
   source venv/bin/activate  # macOS/Linux
   ```

3. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

4. **Set up environment variables**:
   Copy `.env` and ensure these values:
   ```
   POSTGRES_SERVER=localhost
   POSTGRES_PORT=5432
   POSTGRES_USER=postgres
   POSTGRES_PASSWORD=postgres
   POSTGRES_DB=askdoc
   OLLAMA_BASE_URL=http://localhost:11434
   OLLAMA_MODEL=gemma4:latest
   ```

5. **Initialize the database**:
   ```bash
   alembic upgrade head
   ```

6. **Run the FastAPI backend**:
   ```bash
   uvicorn app.main:app --reload --port 8001
   ```

7. **Run the Streamlit frontend** (in a new terminal):
   ```bash
   streamlit run streamlit_app/app.py
   ```

8. **Open your browser**:
   - API docs: `http://localhost:8001/docs`
   - Streamlit UI: `http://localhost:8501`

## Architecture Diagram

### Data Flow

```mermaid
flowchart TD
    A[Raw CSV/JSON Input] -->|POST /ingest| B[FastAPI Backend]
    B --> C[Data Validation & Read-as-Strings]
    C --> D[Data Profiling]
    D --> E[Healing Pipeline]
    E --> F[Anomaly Detection]
    F --> G[Quarantine System]
    G --> H[Clean Table + Metadata in Postgres]
    H --> I[Column Catalog Service]
    I --> J[Ollama LLM via Text-to-SQL]
    J --> K[SQLGuard Validation]
    K --> L[Read-Only PostgreSQL Execution]
    L --> M[Trust Score Computation]
    M --> N[Streamlit UI Response]
```

### Component Services (Docker)

```mermaid
flowchart LR
    subgraph "Docker Compose Services"
        PG[PostgreSQL: askdoc DB]
        OL[Ollama: gemma4:latest]
        API[FastAPI: Port 8001]
        SL[Streamlit: Port 8501]
    end
    PG -->|SQL| API
    OL -->|LLM generation| API
    API -->|HTTP| SL
```

## Setup Instructions

### PostgreSQL Initialization

```bash
# Start PostgreSQL
# Create the database
psql -U postgres -c "CREATE DATABASE askdoc;"
```

### Alembic Migrations

```bash
cd D:/AskDoc
alembic upgrade head  # Creates tables: ingest_batches, column_catalog, quality_log, quarantine
```

### Ollama Model

```bash
# Install and pull the model
ollama pull gemma4:latest
```

### Python Dependencies

```bash
pip install -r requirements.txt
```

## Environment Variables

| Variable | Default | Description |
|---|---|---|
| `POSTGRES_SERVER` | `localhost` | PostgreSQL host |
| `POSTGRES_PORT` | `5432` | PostgreSQL port |
| `POSTGRES_USER` | `postgres` | Database user |
| `POSTGRES_PASSWORD` | `postgres` | Database password |
| `POSTGRES_DB` | `askdoc` | Database name |
| `OLLAMA_BASE_URL` | `http://localhost:11434` | Ollama service URL |
| `OLLAMA_MODEL` | `gemma4:latest` | Local LLM model name |
| `MAX_QUALITY_SCORE` | `100` | Maximum quality score |
| `NULL_RATE_PENALTY_WEIGHT` | `30` | Penalty weight for null rates |
| `REPAIR_PENALTY_WEIGHT` | `20` | Penalty weight for repairs |
| `QUARANTINE_PENALTY_WEIGHT` | `30` | Penalty weight for quarantined rows |
| `DRIFT_PENALTY_WEIGHT` | `20` | Penalty weight for drift detection |
| `ANOMALY_CONTAMINATION` | `0.1` | Isolation Forest contamination |
| `TRUST_THRESHOLD_HIGH` | `80` | Trust: high if score >= 80 |
| `TRUST_THRESHOLD_MEDIUM` | `50` | Trust: medium if score >= 50 |

## API Endpoints

### Health & Root

| Endpoint | Method | Description |
|---|---|---|
| `/health` | `GET` | Health check: `{"status": "healthy", ...}` |
| `/` | `GET` | Root: Welcome message + docs link |

### Ingestion Endpoints

| Endpoint | Method | Description |
|---|---|---|
| `/ingest` | `POST` | Upload CSV/JSON, profile, heal, detect anomalies, quarantine, score |
| `/ingest/{batch_id}` | `GET` | Get batch status and results |
| `/ingest/tables` | `GET` | List all registered table names |
| `/ingest/tables/{table_name}/columns` | `GET` | Get column metadata for a table |

### Query Endpoints

| Endpoint | Method | Description |
|---|---|---|
| `/ask` | `POST` | Natural language question → SQL + answer + trust score |
| `/ask/health` | `GET` | Quick check if ask service is operational |

**POST /ask Request Body:**
```json
{
  "question": "What is the total sales by region?",
  "table_name": "sales"
}
```

**POST /ask Response:**
```json
{
  "answer": "The total sales by region are: North: $1,200.50, South: $850.00, East: $2,100.75, West: $950.00",
  "sql": "SELECT region, SUM(sales) AS total FROM sales GROUP BY region;",
  "trust_score": 85,
  "trust_level": "high",
  "warnings": [],
  "execution_time_ms": 245
}
```

## ML Pipeline

### Profiler

- Infers semantic types (integer, float, date, boolean, string) from string data
- Computes null rates, basic stats (mean, std, min, max, median, q1, q3)
- Handles top categories for string columns

### Healer

- Cleans column names (lowercase, underscores, remove special chars)
- Parses dates from string columns (with coercion)
- Parses numbers (removes $, %, commas)
- Removes exact duplicate rows
- Imputes nulls: median for numeric, mode for dates/strings

### Drift Detector

- Detects column renames using rapidfuzz fuzzy matching (default threshold: 85%)
- Detects null rate spikes relative to baseline
- Runs KS test for distribution shift on numeric columns
- Computes PSI (Population Stability Index) for categorical/binned data

### Anomaly Detector

- Uses scikit-learn Isolation Forest on numeric columns
- Contamination rate configurable via `ANOMALY_CONTAMINATION`
- Returns clean and anomaly DataFrames, plus detection log

### Quality Scorer

- Computes 0-100 quality score per column
- Penalties: null rate (0-30), repairs (0-20), quarantine (0-30), drift (0-20)
- Trust level: high (>=80), medium (>=50), low (<50)
- Table score = average of column scores

### SQLGuard

- Only SELECT statements allowed
- Forbidden keywords: INSERT, UPDATE, DELETE, DROP, TRUNCATE, ALTER, etc.
- Validates tables/columns against allowed schema
- Ensures LIMIT clause is present (adds default 100 if missing)
- Extracts columns used in query for trust scoring

## Streamlit UI

### Two Pages

#### 1. Ingest & Quality (Default)

- File uploader (CSV/JSON)
- Ingest button to process data
- Metrics display: total rows, clean rows, repaired rows, quarantined rows
- Quality score bar chart (plotly) per column
- Quarantine preview: view rejected rows
- Column quality details expander

#### 2. Ask (Text-to-SQL)

- Table selector (dropdown from registered batches)
- Question input area
- Trust score display (color-coded: green=high, yellow=medium, red=low)
- SQL code block shown for transparency
- Results dataframe preview
- Download CSV button for query results
- Schema expander showing column names, types, quality scores

## Docker Deployment

### docker-compose.yml

```yaml
version: '3.8'

services:
  postgres:
    image: postgres:18.3
    environment:
      POSTGRES_USER: postgres
      POSTGRES_PASSWORD: postgres
      POSTGRES_DB: askdoc
    ports:
      - "5432:5432"
    volumes:
      - postgres_data:/var/lib/postgresql/data
    healthcheck:
      test: ["CMD", "pg_isready", "-U", "postgres"]
      interval: 5s
      timeout: 5s
      retries: 5

  ollama:
    image: ollama/ollama:latest
    ports:
      - "11434:11434"
    volumes:
      - ollama_models:/root/.ollama/models

  api:
    build: .
    command: uvicorn app.main:app --host 0.0.0.0 --port 8001
    environment:
      - POSTGRES_SERVER=postgres
      - POSTGRES_PORT=5432
      - POSTGRES_USER=postgres
      - POSTGRES_PASSWORD=postgres
      - POSTGRES_DB=askdoc
      - OLLAMA_BASE_URL=http://ollama:11434
      - OLLAMA_MODEL=gemma4:latest
    ports:
      - "8001:8001"
    depends_on:
      postgres:
        condition: service_healthy
      ollama:
        condition: service_healthy

  streamlit:
    build: .
    command: streamlit run streamlit_app/app.py --server.port 8501 --server.headless true
    environment:
      - POSTGRES_SERVER=postgres
      - POSTGRES_PORT=5432
      - POSTGRES_USER=postgres
      - POSTGRES_PASSWORD=postgres
      - POSTGRES_DB=askdoc
      - OLLAMA_BASE_URL=http://ollama:11434
      - OLLAMA_MODEL=gemma4:latest
    ports:
      - "8501:8501"
    depends_on:
      api:
        condition: service_healthy

volumes:
  postgres_data:
  ollama_models:
```

### Dockerfile

```dockerfile
FROM python:3.11-slim

# Build essentials
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential libpq-dev && \
    rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Install dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy project
COPY . .

# Expose ports
EXPOSE 8000 8501

# Default: run both API and Streamlit
CMD ["python", "app/main.py"]  # Or use docker-compose
```

## Testing

### Running the Test Suite

```bash
python -m pytest tests/ -v
```

### Test Coverage

| Module | Tests | Status |
|---|---|---|
| `test_healer.py` | 12 tests | ✅ All passed |
| `test_drift.py` | 10 tests | ✅ All passed |
| `test_sql_guard.py` | 11 tests | ✅ All passed |

### Test Modules

- **test_healer.py**: Column name cleaning, date parsing, number parsing, duplicate removal, null imputation, full healing pipeline
- **test_drift.py**: Column rename detection, null spike detection, KS test, PSI scoring, drift detection per column type
- **test_sql_guard.py**: SELECT-only validation, forbidden keyword blocking, table/column validation, LIMIT enforcement, column extraction

### Adding New Tests

Add test files in `tests/` directory following the existing pattern. Each file should have functions starting with `test_` and use appropriate assertions.

## Example Questions for Interviews

### Data Ingestion & Quality

1. "Upload a CSV with messy data (typos, bad dates, N/A numbers, duplicates, outliers) and explain how AskDoc processes it."
2. "What quality score would you expect for a column with 20% nulls, 10% repaired values, 5% quarantined, and drift detected?"
3. "How does the healing pipeline handle a column with mixed date formats and non-date strings?"

### Text-to-SQL

4. "Ask: 'What is the total sales by region?' What SQL does AskDoc generate?"
5. "How does AskDoc ensure the generated SQL is read-only and safe?"
6. "What happens if the Ollama LLM generates an invalid SQL — what's the fallback?"

### Trust & Quality

7. "How is the trust score computed, and why use the minimum of column scores?"
8. "Explain the difference between repair, quarantine, and drift detection."
9. "If a column has quality score 30 and another has 90, what's the table trust level?"

### Architecture & Design

10. "Walk me through the data flow from CSV ingestion to query answer."
11. "How would you modify AskDoc to support MySQL instead of PostgreSQL?"
12. "What changes would you make to handle real-time data streaming?"

## Interview Talking Points

### Design Decisions

- **"No silent coercion"** — We read all data as strings first, then infer types. This prevents unexpected type conversions that could mask data quality issues.

- **"Quarantine, don't drop"** — Every rejected row is logged in the `quarantine` table with reason, column, and original value. This maintains an audit trail and allows re-processing if needed.

- **Trust = min(column scores)** — Using the minimum ensures that no single bad column drags down the overall trust, but the worst column dominates. This is safer than averaging, which could hide a catastrophically bad column.

- **SQLGuard with sqlglot** — We use sqlglot for parsing rather than regex, which gives us proper AST-based validation. This catches issues like subqueries, CTEs, and complex column references reliably.

### ML Pipeline

- **Profiler infers from strings** — Since we read as strings, `infer_dtype` tries numeric → date → boolean → string in that order, which matches typical data cleaning workflows.

- **Isolation Forest on numeric columns only** — Anomaly detection is limited to numeric features to avoid misclassifying string categories as anomalies.

- **Drift detection uses rapidfuzz** — Fuzzy matching for column renames is much more robust than exact string matching, especially when column naming conventions change.

### Debug & Troubleshooting

- If Ollama is slow, check `gemma4:latest` is pulled and Ollama is running.
- If SQLGuard rejects valid queries, check `allowed_tables` and `allowed_columns` in the `/ask` route.
- If quality scores seem off, adjust the penalty weights in `app/config.py`.
- Quarantined rows can be viewed via `/ingest/tables/{table_name}/quality` or the Streamlit UI.

## Project Structure

```
D:/AskDoc/
├── CLAUDE.md                 # Project roadmap & design rules
├── requirements.txt          # Python dependencies
├── .env                      # Environment variables (local)
├── alembic/                  # Database migrations
├── app/
│   ├── __init__.py
│   ├── main.py               # FastAPI app
│   ├── config.py             # Settings/Pydantic
│   ├── database.py           # SQLAlchemy engines
│   ├── models.py             # SQLAlchemy ORM
│   ├── schemas.py            # Pydantic schemas
│   ├── routes/
│   │   ├── __init__.py
│   │   ├── ingest.py         # POST /ingest
│   │   └── ask.py            # POST /ask
│   ├── ml/
│   │   ├── __init__.py
│   │   ├── profiler.py       # Data profiling
│   │   ├── healer.py         # Data cleaning pipeline
│   │   ├── drift.py          # Drift detection
│   │   ├── anomaly.py        # Isolation Forest
│   │   ├── sql_guard.py      # SQL validation
│   │   └── scorer.py         # Quality scoring
│   └── text2sql.py           # LLM + fallback SQL generation
├── sample_data/
│   ├── clean_sales.csv       # Clean demo data (10 rows)
│   └── broken_sales.csv      # Broken demo data (15 rows, with issues)
├── streamlit_app/
│   ├── app.py                # Entry point
│   └── pages/
│       ├── ingest.py         # Ingest & Quality UI
│       └── ask.py            # Text-to-SQL UI
├── tests/
│   ├── __init__.py
│   ├── conftest.py           # Pytest fixtures
│   ├── test_healer.py        # Healer tests
│   ├── test_drift.py         # Drift detection tests
│   └── test_sql_guard.py     # SQL guard tests
├── Dockerfile                # Docker image definition
└── docker-compose.yml        # Multi-service orchestration
```

## Dependencies (requirements.txt)

```
fastapi
uvicorn[standard]
sqlalchemy[asyncio]
alembic
psycopg2-binary
asyncpg
pandas
numpy
scikit-learn
scipy
rapidfuzz
sqlglot
ollama
streamlit
python-dotenv
pytest
```

## License

This project is for interview/demo purposes. See `CLAUDE.md` for design attribution.
