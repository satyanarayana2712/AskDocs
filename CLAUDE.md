# AskDoc — AI-Powered Data Quality & Query Engine

AskDoc is an intelligent system that ingests messy raw data, profiles it for quality, and allows users to query it using plain English.

## Architecture

```
CSV / JSON ───► FastAPI (POST /ingest) ──► Database (Postgres)
                                    ▼
                          AI/ML DataDoctor
(Profiler, Drift Detector, Healer, Anomaly Detector, Quality Scorer)
                                    ▼
                        Text-to-SQL (Ollama + SQLGuard)
                                    ▼
                         Streamlit UI (Demo)
```

## Roadmap & Milestones

### Milestone 1: Foundation (Dec 23)

- [ ] Set up Project structure, Git repo, and `CLAUDE.md`
- [ ] Database setup (Postgres + SQLAlchemy + `alembic` migrations)
- [ ] API skeleton (FastAPI)
- [ ] Ingestion endpoint (`POST /ingest`) with basic profiling

### Milestone 2: Data Doctor (Dec 24)

- [ ] Drift detection (schema, distribution shift)
- [ ] Healing logic (deduplication, date/number formatting, imputation)
- [ ] Anomaly detection (Isolation Forest) & Quarantine system

### Milestone 3: AI Query Flow (Dec 25)

- [ ] Catalog service (for LLM context)
- [ ] Ollama integration (Local LLM for SQL generation)
- [ ] SQLGuard (sqlglot for read-only validation)

### Milestone 4: Trust Scoring & UI (Dec 26)

- [ ] Quality-aware trust scoring system
- [ ] Streamlit dashboard (Ingest view & Ask view)

### Milestone 5: Testing & Packaging (Dec 27-28)

- [ ] Unit/Integration tests
- [ ] Dockerize project
- [ ] Documentation (README.md) & Demo recording

## Design Rules

- No silent coercion: all raw data read as strings.
- Quarantine, don't drop: always maintain an audit trail of rejected rows.
- Defensive AI: read-only SQL connections + query parsing guard.
- Trust = minimum(column quality scores).
