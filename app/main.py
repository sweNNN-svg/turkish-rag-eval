import logging
import tempfile
import time
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile

from app.chain import ask
from app.config import get_settings
from app.database import init_db, save_eval_result
from app.evaluator import run_evaluation
from app.ingest import get_chunks, parse_document
from app.models import AskRequest, AskResponse, HealthResponse, IngestResponse
from app.vectorstore import store_documents

logger = logging.getLogger(__name__)

settings = get_settings()


app = FastAPI(
    title="Turkish Enterprise RAG",
    description="RAG pipeline with evaluation for Turkish documents",
    version=settings.app_version,
)


@app.on_event("startup")
async def startup_event() -> None:
    """Uygulama başladığında DB'yi başlat."""
    init_db()


MAX_FILE_SIZE = 25 * 1024 * 1024  # 25 MB

ALLOWED_CONTENT_TYPES = {
    "application/pdf",
    "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
}

ALLOWED_EXTENSIONS = {".pdf", ".docx"}


async def _save_upload_to_temp(file: UploadFile) -> Path:
    """Yüklenen dosyayı geçici dosyaya yaz, boyut limitini kontrol et."""

    if not file.filename:
        raise ValueError("Dosya adı gerekli.")

    suffix = Path(file.filename).suffix.lower()

    if suffix not in ALLOWED_EXTENSIONS:
        raise ValueError(f"Desteklenmeyen dosya uzantısı: {suffix}")

    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        total_bytes = 0

        while chunk := await file.read(1024 * 1024):
            total_bytes += len(chunk)

            if total_bytes > MAX_FILE_SIZE:
                raise HTTPException(
                    status_code=413,
                    detail="Dosya çok büyük. Maksimum 25 MB.",
                )

            tmp.write(chunk)

        return Path(tmp.name)


@app.post("/ask", response_model=AskResponse)
async def ask_question(request: AskRequest) -> AskResponse:
    """Soruyu yanıtla ve evaluation metriklerini kaydet."""
    collection = request.collection_name or "turkish_rag"
    strategy = request.chunking_strategy
    try:
        start = time.time()
        answer, sources = ask(
            question=request.question,
            collection_name=collection,
        )
        latency_ms = int((time.time() - start) * 1000)

        scores = run_evaluation(
            question=request.question,
            answer=answer,
            contexts=sources,
        )

        save_eval_result(
            question=request.question,
            answer=answer,
            collection_name=collection,
            chunking_strategy=strategy,
            faithfulness=scores["faithfulness"],
            answer_relevancy=scores["answer_relevancy"],
            context_precision=scores["context_precision"],
            latency_ms=latency_ms,
        )

        return AskResponse(
            answer=answer,
            source_documents=sources,
            evaluation_scores=scores,
        )
    except RuntimeError as e:
        logger.error("Soru yanıtlama hatası: %s", e)
        raise HTTPException(
            status_code=500,
            detail="Soru yanıtlanırken bir hata oluştu.",
        ) from e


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

    if file.content_type not in ALLOWED_CONTENT_TYPES:
        raise HTTPException(
            status_code=415,
            detail=f"Desteklenmeyen dosya tipi: {file.content_type}",
        )

    tmp_path: Path | None = None

    try:
        tmp_path = await _save_upload_to_temp(file)

        text = parse_document(tmp_path)

        chunks = get_chunks(text, chunking_strategy)

        stored = store_documents(chunks, collection_name)

        return IngestResponse(
            message="Döküman başarıyla işlendi.",
            chunks_processed=stored,
            collection_name=collection_name,
        )

    except HTTPException:
        raise

    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e)) from e

    except RuntimeError as e:
        logger.error("Döküman işleme hatası: %s", e)

        raise HTTPException(
            status_code=500,
            detail="Döküman işlenirken sunucu tarafında bir hata oluştu.",
        ) from e

    finally:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)
