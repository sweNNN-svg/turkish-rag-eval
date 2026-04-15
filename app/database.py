import logging
from datetime import datetime, timezone

import psycopg2

from app.config import get_settings

logger = logging.getLogger(__name__)

CREATE_TABLE_SQL = """
CREATE TABLE IF NOT EXISTS eval_results (
    id SERIAL PRIMARY KEY,
    created_at TIMESTAMP WITH TIME ZONE DEFAULT NOW(),
    question TEXT NOT NULL,
    answer TEXT NOT NULL,
    collection_name TEXT NOT NULL,
    chunking_strategy TEXT NOT NULL,
    faithfulness FLOAT,
    answer_relevancy FLOAT,
    context_precision FLOAT,
    latency_ms INTEGER
);
"""


def get_connection():
    """PostgreSQL bağlantısı döndür."""
    settings = get_settings()
    return psycopg2.connect(str(settings.postgres_url))


def init_db() -> None:
    """Tabloyu oluştur."""
    try:
        conn = get_connection()
        with conn:
            with conn.cursor() as cur:
                cur.execute(CREATE_TABLE_SQL)
        conn.close()
        logger.info("Veritabanı başlatıldı.")
    except Exception as e:
        logger.error("Veritabanı başlatma hatası: %s", e)
        raise RuntimeError(f"Veritabanı başlatılamadı: {e}") from e


def save_eval_result(
    question: str,
    answer: str,
    collection_name: str,
    chunking_strategy: str,
    faithfulness: float | None,
    answer_relevancy: float | None,
    context_precision: float | None,
    latency_ms: int,
) -> None:
    """Evaluation sonucunu kaydet."""
    try:
        conn = get_connection()
        with conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    INSERT INTO eval_results (
                        question, answer, collection_name, chunking_strategy,
                        faithfulness, answer_relevancy, context_precision, latency_ms
                    ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
                    """,
                    (
                        question,
                        answer,
                        collection_name,
                        chunking_strategy,
                        faithfulness,
                        answer_relevancy,
                        context_precision,
                        latency_ms,
                    ),
                )
        conn.close()
    except Exception as e:
        logger.error("Eval sonucu kaydedilemedi: %s", e)
