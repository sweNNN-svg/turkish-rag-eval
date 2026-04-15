from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import JSONResponse

from app.config import get_settings
from app.ingest import get_chunks, parse_document
from app.models import HealthResponse, IngestResponse
from app.vectorstore import store_documents

settings = get_settings()

app = FastAPI(
    title="Turkish Enterprise RAG",
    description="RAG pipeline with evaluation for Turkish documents",
    version=settings.app_version,
)


@app.get("/health", response_model=HealthResponse)
async def health_check() -> HealthResponse:
    """Sistem sağlık kontrolü."""
    return HealthResponse(status="ok", version=settings.app_version)


@app.post("/ingest", response_model=IngestResponse)
async def ingest_document(
    file: UploadFile = File(...),
    collection_name: str = "turkish_rag",
    chunking_strategy: str = "fixed",
) -> IngestResponse:
    """Döküman yükle, parse et, chunk'la, Qdrant'a yaz."""
    allowed_types = {
        "application/pdf",
        "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    }
    if file.content_type not in allowed_types:
        raise HTTPException(
            status_code=415,
            detail=f"Desteklenmeyen dosya tipi: {file.content_type}",
        )

    try:
        import tempfile
        from pathlib import Path

        content = await file.read()
        suffix = Path(file.filename).suffix

        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            tmp.write(content)
            tmp_path = Path(tmp.name)

        text = parse_document(tmp_path)
        chunks = get_chunks(text, chunking_strategy)
        stored = store_documents(chunks, collection_name)
        tmp_path.unlink(missing_ok=True)

        return IngestResponse(
            message="Döküman başarıyla işlendi.",
            chunks_processed=stored,
            collection_name=collection_name,
        )

    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e)) from e
    except RuntimeError as e:
        raise HTTPException(status_code=500, detail=str(e)) from e
