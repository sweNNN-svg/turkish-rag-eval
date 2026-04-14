from typing import Literal

from pydantic import BaseModel


class HealthResponse(BaseModel):
    status: str
    version: str


class IngestRequest(BaseModel):
    collection_name: str | None = None


class IngestResponse(BaseModel):
    message: str
    chunks_processed: int
    collection_name: str


class AskRequest(BaseModel):
    question: str
    collection_name: str | None = None
    chunking_strategy: Literal["fixed", "semantic"] = "fixed"


class AskResponse(BaseModel):
    answer: str
    source_documents: list[str]
    evaluation_scores: dict[str, float] | None = None
