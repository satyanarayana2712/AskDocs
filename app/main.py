"""AskDoc FastAPI application."""
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.config import settings
from app.database import close_db, init_db
from app.routes import ingest as ingest_router
from app.routes import ask as ask_router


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

# CORS middleware for Streamlit frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Routers
app.include_router(ingest_router.router, prefix="/ingest", tags=["Ingestion"])
app.include_router(ask_router.router, prefix="/ask", tags=["Query"])


@app.get("/health", tags=["Health"])
async def health():
    """Health check endpoint."""
    return {"status": "healthy", "service": settings.APP_NAME, "version": settings.APP_VERSION}


@app.get("/", tags=["Health"])
async def root():
    return {
        "message": "Welcome to AskDoc - AI-Powered Data Quality & Query Engine",
        "docs": "/docs",
        "health": "/health",
    }