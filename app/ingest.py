from pathlib import Path

from docx import Document as DocxDocument
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader

from app.config import get_settings

settings = get_settings()


def parse_pdf(file_path: Path) -> str:
    """PDF dosyasından düz metin çıkar."""
    reader = PdfReader(str(file_path))
    return "\n".join(
        page.extract_text() for page in reader.pages if page.extract_text()
    )


def parse_docx(file_path: Path) -> str:
    """DOCX dosyasından düz metin çıkar."""
    try:
        doc = DocxDocument(str(file_path))
        return "\n".join(para.text for para in doc.paragraphs if para.text.strip())
    except FileNotFoundError:
        raise FileNotFoundError(f"DOCX dosyası bulunamadı: {file_path}")
    except Exception as e:
        raise ValueError(f"DOCX dosyası okunamadı: {file_path}. Hata: {e}")


def parse_document(file_path: Path) -> str:
    """Dosya uzantısına göre doğru parser'ı seç."""
    suffix = file_path.suffix.lower()
    if suffix == ".pdf":
        return parse_pdf(file_path)
    if suffix == ".docx":
        return parse_docx(file_path)
    raise ValueError(f"Desteklenmeyen dosya formatı: {suffix}")


def chunk_fixed(text: str) -> list[Document]:
    """Sabit boyutlu chunking stratejisi."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
    )
    return splitter.create_documents([text])


def chunk_semantic(text: str) -> list[Document]:
    """Cümle sınırlarını dikkate alan chunking stratejisi."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
        separators=["\n\n", "\n", ". ", "! ", "? ", " ", ""],
    )
    return splitter.create_documents([text])


def get_chunks(text: str, strategy: str = "fixed") -> list[Document]:
    """Strateji adına göre chunking fonksiyonunu çağır."""
    strategies = {
        "fixed": chunk_fixed,
        "semantic": chunk_semantic,
    }
    if strategy not in strategies:
        raise ValueError(f"Geçersiz strateji: {strategy}. Geçerli: {list(strategies)}")
    return strategies[strategy](text)
