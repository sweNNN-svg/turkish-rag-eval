import logging

from datasets import Dataset
from ragas import evaluate
from ragas.metrics import answer_relevancy, context_precision, faithfulness

logger = logging.getLogger(__name__)


def run_evaluation(
    question: str,
    answer: str,
    contexts: list[str],
) -> dict[str, float]:
    """RAGAS metriklerini hesapla."""
    try:
        dataset = Dataset.from_dict(
            {
                "question": [question],
                "answer": [answer],
                "contexts": [contexts],
            }
        )
        result = evaluate(
            dataset,
            metrics=[faithfulness, answer_relevancy, context_precision],
        )
        return {
            "faithfulness": round(float(result["faithfulness"]), 4),
            "answer_relevancy": round(float(result["answer_relevancy"]), 4),
            "context_precision": round(float(result["context_precision"]), 4),
        }
    except Exception as e:
        logger.error("RAGAS evaluation hatası: %s", e)
        return {
            "faithfulness": None,
            "answer_relevancy": None,
            "context_precision": None,
        }
