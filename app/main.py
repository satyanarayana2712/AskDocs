"""AskDoc FastAPI application."""
import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.config import settings
from app.database import close_db, init_db
from app.routes import ingest as ingest_router
from app.routes import ask as ask_router

logging.basicConfig(
    level=getattr(logging, settings.LOG_LEVEL.upper(), logging.INFO),
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan events."""
    # Startup
    await init_db()
    yield
    # Shutdown
    await close_db()


app = FastAPI(
    title=settings.APP_NAME,
    version=settings.APP_VERSION,
    description="AI-Powered Data Quality & Query Engine with PostgreSQL + Ollama",
    lifespan=lifespan,
)

# CORS middleware for Streamlit frontend (local & Streamlit Cloud)
cors_origins = settings.cors_origins_list
app.add_middleware(
    CORSMiddleware,
    allow_origins=cors_origins,
    allow_credentials="*" not in cors_origins,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Routers
app.include_router(ingest_router.router, prefix="/ingest", tags=["Ingestion"])
app.include_router(ask_router.router, prefix="/ask", tags=["Query"])


@app.get("/health", tags=["Health"])
async def health():
    """Health check endpoint."""
    return {
        "status": "healthy",
        "service": settings.APP_NAME,
        "version": settings.APP_VERSION,
        "environment": "cloud" if settings.is_cloud_environment else "local",
        "llm_provider": settings.active_llm_provider,
        "gemini_key_configured": bool(settings.GEMINI_API_KEY),
        "gemini_model": settings.GEMINI_MODEL,
    }


@app.get("/", tags=["Health"])
async def root():
    return {
        "message": "Welcome to AskDoc - AI-Powered Data Quality & Query Engine",
        "docs": "/docs",
        "health": "/health",
    }