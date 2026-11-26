import logging
import os
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from backend.app.api.routes import router
from backend.app.core.config import (
    MODEL_PATH,
    RESULTS_DIR,
    MODEL_NAME,
)

from backend.app.services.inference import InferenceEngine


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s"
)

logger = logging.getLogger("FireGuardAI")


@asynccontextmanager
async def lifespan(app: FastAPI):

    logger.info("Starting FireGuardAI Backend")

    if not MODEL_PATH.is_file():
        raise RuntimeError(
            f"Required ONNX model not found: {MODEL_PATH}"
        )

    RESULTS_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    # Load the model once during application startup.
    app.state.inference_engine = InferenceEngine(
        MODEL_PATH
    )

    logger.info("Model initialized successfully")

    yield

    app.state.inference_engine = None

    logger.info("FireGuardAI Backend stopped")


app = FastAPI(
    title="FireGuardAI API",
    description=(
        "AI-powered Fire and Smoke Detection API "
        "using YOLO26n and ONNX Runtime."
    ),
    version="1.0.0",
    lifespan=lifespan,
    docs_url="/docs",
    redoc_url="/redoc"
)


# Development CORS configuration.
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://127.0.0.1:5173",
        "http://localhost:5173",
        os.getenv("FRONTEND_ORIGIN", "https://fireguardai-web-70milionlion.onrender.com"),
    ],
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


app.include_router(router)


@app.get("/")
def root():

    return {
        "project": "FireGuardAI",
        "model": MODEL_NAME,
        "message": "FireGuardAI API is running.",
        "documentation": "/docs",
        "health": "/api/v1/health"
    }
