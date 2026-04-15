from typing import Literal

from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    status: str
    version: str


class IngestRequest(BaseModel):
    collection_name: str | None = Field(default=None, min_length=1)


class IngestResponse(BaseModel):
    message: str
    chunks_processed: int = Field(ge=0)
    collection_name: str


class AskRequest(BaseModel):
    question: str = Field(min_length=1)
    collection_name: str | None = Field(default=None, min_length=1)
    chunking_strategy: Literal["fixed", "semantic"] = "fixed"


class AskResponse(BaseModel):
    answer: str
    source_documents: list[str]
    evaluation_scores: dict[str, float | None] | None = None
