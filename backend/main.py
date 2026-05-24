import logging
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from config import settings
from database import engine
from models import Base
from predictor import RiceLeafPredictor
from routes import auth, diseases, history, predict

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Create tables (for development; use Alembic migrations in production)
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)

    # Load ML model once
    model_path = settings.MODEL_PATH
    class_names_path = str(Path(model_path).parent / "class_names.json")
    app.state.predictor = RiceLeafPredictor(model_path, class_names_path)

    yield

    await engine.dispose()


app = FastAPI(
    title="Rice Leaf Disease Detection API",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins_list,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(auth.router)
app.include_router(predict.router)
app.include_router(history.router)
app.include_router(diseases.router)


@app.get("/health")
async def health():
    model_loaded = app.state.predictor.model is not None
    return {
        "status": "ok",
        "model_loaded": model_loaded,
        "classes": app.state.predictor.class_names,
    }
