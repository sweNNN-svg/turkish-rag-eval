import logging

from langchain_anthropic import ChatAnthropic
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough

from app.config import get_settings
from app.vectorstore import get_retriever

logger = logging.getLogger(__name__)

PROMPT_TEMPLATE = """Sen Türkçe kurumsal dökümanlar üzerinde çalışan bir yapay zeka asistanısın.
Aşağıdaki bağlam bilgilerini kullanarak soruyu yanıtla.
Bağlamda cevap yoksa "Bu konuda yeterli bilgiye sahip değilim." de.
Cevabını Türkçe ver.

Bağlam:
{context}

Soru: {question}

Cevap:"""


def _format_docs(docs) -> str:
    """Dökümanları string'e çevir."""
    return "\n\n".join(doc.page_content for doc in docs)


def build_rag_chain(collection_name: str):
    """RAG chain oluştur."""
    try:
        settings = get_settings()
        retriever = get_retriever(collection_name)
        llm = ChatAnthropic(
            model="claude-sonnet-4-6",
            api_key=settings.anthropic_api_key.get_secret_value(),
            max_tokens=1024,
        )
        prompt = ChatPromptTemplate.from_template(PROMPT_TEMPLATE)
        chain = (
            {"context": retriever | _format_docs, "question": RunnablePassthrough()}
            | prompt
            | llm
            | StrOutputParser()
        )
        return chain, retriever
    except Exception as e:
        raise RuntimeError(f"RAG chain oluşturulamadı: {e}") from e


def ask(question: str, collection_name: str) -> tuple[str, list[str]]:
    """Soruyu yanıtla, cevap ve kaynak dökümanları döndür."""
    try:
        chain, retriever = build_rag_chain(collection_name)
        source_docs = retriever.invoke(question)
        source_texts = [doc.page_content[:200] for doc in source_docs]
        answer = chain.invoke(question)
        return answer, source_texts
    except RuntimeError:
        raise
    except Exception as e:
        raise RuntimeError(f"Soru yanıtlanamadı: {e}") from e
