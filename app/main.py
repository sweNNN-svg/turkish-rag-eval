from fastapi import FastAPI
from pydantic import BaseModel

from app.config import get_settings
from app.models import HealthResponse

settings = get_settings()

app = FastAPI(
    title="Turkish Enterprise RAG",
    description="RAG pipeline with evaluation for Turkish documents",
    version="0.1.0",
)


class HealthResponse(BaseModel):
    status: str
    version: str


@app.get("/health", response_model=HealthResponse)
async def health_check():
    return HealthResponse(status="ok", version=settings.app_version)
