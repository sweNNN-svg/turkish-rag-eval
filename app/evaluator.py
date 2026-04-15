
import logging



from datasets import Dataset

from langchain_anthropic import ChatAnthropic

from ragas import evaluate

from ragas.llms import LangchainLLMWrapper

from ragas.metrics import answer_relevancy, faithfulness



from app.config import get_settings



logger = logging.getLogger(__name__)





def _safe_float(value) -> float | None:

    """Liste veya scalar değeri güvenli float'a çevir."""

    try:

        if isinstance(value, list):

            return round(float(value[0]), 4) if value else None

        return round(float(value), 4)

    except (TypeError, ValueError, IndexError):

        return None





def run_evaluation(

    question: str,

    answer: str,

    contexts: list[str],

) -> dict[str, float]:

    """RAGAS metriklerini hesapla."""

    try:

        settings = get_settings()

        llm = LangchainLLMWrapper(

            ChatAnthropic(

                model="claude-haiku-4-5-20251001",

                api_key=settings.anthropic_api_key.get_secret_value(),

            )

        )

        dataset = Dataset.from_dict(

            {

                "question": [question],

                "answer": [answer],

                "contexts": [contexts],

            }

        )

        result = evaluate(

            dataset,

            metrics=[faithfulness, answer_relevancy],

            llm=llm,

        )

        return {

            "faithfulness": _safe_float(result["faithfulness"]),

            "answer_relevancy": _safe_float(result["answer_relevancy"]),

            "context_precision": None,

        }

    except Exception as e:

        logger.error("RAGAS evaluation hatası: %s", e)

        return {

            "faithfulness": None,

            "answer_relevancy": None,

            "context_precision": None,

        }

