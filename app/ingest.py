from pathlib import Path
from typing import Literal

from docx import Document as DocxDocument
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader

from app.config import get_settings


def parse_pdf(file_path: Path) -> str:
    """PDF dosyasından düz metin çıkar."""

    try:
        reader = PdfReader(str(file_path))

        pages_text: list[str] = []

        for page in reader.pages:
            page_text = page.extract_text()

            if page_text:
                pages_text.append(page_text)

        return "\n".join(pages_text)

    except FileNotFoundError as e:
        raise FileNotFoundError(f"PDF dosyası bulunamadı: {file_path}") from e

    except PermissionError as e:
        raise PermissionError(f"PDF dosyasına erişilemiyor: {file_path}") from e

    except Exception as e:
        raise ValueError(f"PDF dosyası okunamadı: {file_path}. Hata: {e}") from e


def parse_docx(file_path: Path) -> str:
    """DOCX dosyasından düz metin çıkar."""

    try:
        doc = DocxDocument(str(file_path))

        return "\n".join(para.text for para in doc.paragraphs if para.text.strip())

    except FileNotFoundError as e:
        raise FileNotFoundError(f"DOCX dosyası bulunamadı: {file_path}") from e

    except Exception as e:
        raise ValueError(f"DOCX dosyası okunamadı: {file_path}. Hata: {e}") from e


def parse_document(file_path: Path) -> str:
    """Dosya uzantısına göre doğru parser'ı seç."""

    suffix = file_path.suffix.lower()

    if suffix == ".pdf":
        return parse_pdf(file_path)

    if suffix == ".docx":
        return parse_docx(file_path)

    raise ValueError(f"Desteklenmeyen dosya formatı: {suffix}")


def _build_splitter(
    separators: list[str] | None = None,
) -> RecursiveCharacterTextSplitter:
    """Ayarlardan splitter oluştur."""

    try:
        settings = get_settings()

        kwargs: dict = {
            "chunk_size": settings.chunk_size,
            "chunk_overlap": settings.chunk_overlap,
        }

        if separators is not None:
            kwargs["separators"] = separators

        return RecursiveCharacterTextSplitter(**kwargs)

    except Exception as e:
        raise RuntimeError(f"Chunk splitter oluşturulamadı: {e}") from e


def chunk_fixed(text: str) -> list[Document]:
    """Sabit boyutlu chunking stratejisi."""

    try:
        splitter = _build_splitter()

        return splitter.create_documents([text])

    except Exception as e:
        raise RuntimeError(f"Fixed chunking başarısız: {e}") from e


def chunk_semantic(text: str) -> list[Document]:
    """Cümle sınırlarını dikkate alan chunking stratejisi."""

    try:
        splitter = _build_splitter(separators=["\n\n", "\n", ". ", "! ", "? ", " ", ""])

        return splitter.create_documents([text])

    except Exception as e:
        raise RuntimeError(f"Semantic chunking başarısız: {e}") from e


def get_chunks(
    text: str, strategy: Literal["fixed", "semantic"] = "fixed"
) -> list[Document]:
    """Strateji adına göre chunking fonksiyonunu çağır."""

    strategies = {
        "fixed": chunk_fixed,
        "semantic": chunk_semantic,
    }

    if strategy not in strategies:
        raise ValueError(f"Geçersiz strateji: {strategy}. Geçerli: {list(strategies)}")

    return strategies[strategy](text)
