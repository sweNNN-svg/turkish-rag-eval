
import logging

from langchain_core.documents import Document
from langchain_ollama import OllamaEmbeddings
from langchain_qdrant import QdrantVectorStore
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams

from app.config import get_settings

logger = logging.getLogger(__name__)





def get_embeddings() -> OllamaEmbeddings:

    """Embedding modelini döndür."""

    try:

        settings = get_settings()

        return OllamaEmbeddings(

            model=settings.ollama_embedding_model,

            base_url=settings.ollama_base_url,

        )

    except Exception as e:

        raise RuntimeError(f"Embeddings oluşturulamadı: {e}") from e





def get_qdrant_client() -> QdrantClient:

    """Qdrant client'ı döndür."""

    settings = get_settings()

    return QdrantClient(host=settings.qdrant_host, port=settings.qdrant_port)





def ensure_collection(client: QdrantClient, collection_name: str) -> None:

    """Collection yoksa oluştur."""

    collections = [c.name for c in client.get_collections().collections]

    if collection_name not in collections:

        client.create_collection(

            collection_name=collection_name,

            vectors_config=VectorParams(size=768, distance=Distance.COSINE),

        )





def store_documents(

    documents: list[Document],

    collection_name: str,

) -> int:

    """Dökümanları embed edip Qdrant'a yaz."""

    try:

        client = get_qdrant_client()

        ensure_collection(client, collection_name)

        embeddings = get_embeddings()

        vectorstore = QdrantVectorStore(

            client=client,

            collection_name=collection_name,

            embedding=embeddings,

        )

        vectorstore.add_documents(documents)

        return len(documents)

    except Exception as e:

        raise RuntimeError(f"Qdrant'a yazma başarısız: {e}") from e





def get_retriever(collection_name: str, k: int | None = None):

    """Qdrant retriever döndür."""

    try:

        settings = get_settings()

        client = get_qdrant_client()

        embeddings = get_embeddings()

        vectorstore = QdrantVectorStore(

            client=client,

            collection_name=collection_name,

            embedding=embeddings,

        )

        return vectorstore.as_retriever(

            search_kwargs={"k": k or settings.top_k}

        )

    except Exception as e:

        raise RuntimeError(f"Retriever oluşturulamadı: {e}") from e

