
"""

Fixed vs Semantic chunking stratejilerini RAGAS metrikleriyle karşılaştır.

Kullanım: python scripts/compare_chunking.py

"""



from __future__ import annotations

import json
import sys
import time
from pathlib import Path

from dotenv import load_dotenv

sys.path.insert(0, str(Path(__file__).parent.parent))



load_dotenv()



from app.chain import ask  # noqa: E402
from app.evaluator import run_evaluation  # noqa: E402
from app.ingest import get_chunks  # noqa: E402
from app.vectorstore import get_qdrant_client, store_documents  # noqa: E402

SAMPLE_TEXT = """

Şirket Veri Güvenliği Politikası



1. Giriş

Bu politika, şirketimizin veri güvenliği standartlarını tanımlar.

Tüm çalışanlar bu politikaya uymak zorundadır.



2. Kapsam

Bu politika tüm çalışanları, sistemleri ve veri işleme süreçlerini kapsar.

Üçüncü taraf tedarikçiler de bu politikaya tabi tutulur.



3. Veri Sınıflandırması

Veriler üç kategoride sınıflandırılır:

- Gizli: Yalnızca yetkili personel erişebilir.

- Dahili: Tüm çalışanlar erişebilir.

- Genel: Kamuya açık bilgiler.



4. Erişim Kontrolü

Gizli verilere yalnızca yetkili personel erişebilir.

Erişim talepleri IT departmanına iletilmelidir.

Yetkisiz erişim disiplin cezasına yol açar.



5. Şifreleme

Tüm gizli veriler AES-256 ile şifrelenir.

Aktarım sırasında TLS 1.3 kullanılır.

Şifreleme anahtarları 90 günde bir yenilenir.

"""



TEST_QUESTIONS = [

    "Veri sınıflandırması kaç kategoride yapılıyor?",

    "Gizli verilere kimler erişebilir?",

    "Hangi şifreleme standardı kullanılıyor?",

]



STRATEGIES = ["fixed", "semantic"]





def _safe_avg(values: list[float | None]) -> float | None:

    """None olmayan değerlerin ortalamasını al."""

    valid = [v for v in values if v is not None]

    return round(sum(valid) / len(valid), 4) if valid else None





def run_comparison() -> dict:

    """Her strateji için chunk'la, soru sor, skorları topla."""

    results = {}



    for strategy in STRATEGIES:

        print(f"\n{'=' * 50}")

        print(f"Strateji: {strategy.upper()}")

        print("=" * 50)



        collection_name = f"comparison_{strategy}"

        chunks = get_chunks(SAMPLE_TEXT, strategy)

        print(f"Chunk sayısı: {len(chunks)}")



        client = get_qdrant_client()
        if collection_name in [c.name for c in client.get_collections().collections]:
            client.delete_collection(collection_name)
        store_documents(chunks, collection_name)

        print(f"Qdrant'a yazıldı: {collection_name}")



        strategy_scores = []



        for question in TEST_QUESTIONS:

            print(f"\nSoru: {question}")

            try:

                start = time.time()

                answer, sources = ask(question, collection_name)

                latency = int((time.time() - start) * 1000)

                scores = run_evaluation(

                    question=question,

                    answer=answer,

                    contexts=sources,

                )

                scores["latency_ms"] = latency

                strategy_scores.append(scores)

                print(f"  Faithfulness:      {scores['faithfulness']}")

                print(f"  Answer Relevancy:  {scores['answer_relevancy']}")

                print(f"  Latency:           {latency}ms")

            except Exception as e:

                print(f"  HATA: {e}")

                strategy_scores.append({

                    "faithfulness": None,

                    "answer_relevancy": None,

                    "latency_ms": None,

                })



        avg_scores = {

            "faithfulness": _safe_avg(

                [s["faithfulness"] for s in strategy_scores]

            ),

            "answer_relevancy": _safe_avg(

                [s["answer_relevancy"] for s in strategy_scores]

            ),

            "avg_latency_ms": _safe_avg(

                [float(s["latency_ms"]) if s["latency_ms"] is not None else None

                 for s in strategy_scores]

            ),

            "chunk_count": len(chunks),

        }



        results[strategy] = avg_scores

        print(f"\nOrtalama skorlar ({strategy}): {json.dumps(avg_scores, indent=2)}")



    return results





def print_summary(results: dict) -> None:

    """Karşılaştırma tablosunu yazdır."""

    print(f"\n{'=' * 60}")

    print("ÖZET KARŞILAŞTIRMA")

    print("=" * 60)

    print(f"{'Metrik':<25} {'Fixed':>12} {'Semantic':>12} {'Kazanan':>10}")

    print("-" * 60)



    metrics = ["faithfulness", "answer_relevancy"]

    for metric in metrics:

        fixed_val = results["fixed"][metric]

        semantic_val = results["semantic"][metric]

        if fixed_val is None or semantic_val is None:

            print(f"{metric:<25} {'N/A':>12} {'N/A':>12} {'-':>10}")

        else:

            winner = "semantic" if semantic_val > fixed_val else "fixed"

            print(

                f"{metric:<25} {fixed_val:>12.4f} "

                f"{semantic_val:>12.4f} {winner:>10}"

            )



    print("-" * 60)

    print(

        f"{'avg_latency_ms':<25} "

        f"{results['fixed']['avg_latency_ms']:>12} "

        f"{results['semantic']['avg_latency_ms']:>12}"

    )

    print(

        f"{'chunk_count':<25} "

        f"{results['fixed']['chunk_count']:>12} "

        f"{results['semantic']['chunk_count']:>12}"

    )





if __name__ == "__main__":

    results = run_comparison()

    print_summary(results)



    output_path = Path("scripts/comparison_results.json")

    try:

        output_path.write_text(json.dumps(results, indent=2, ensure_ascii=False))

        print(f"\nSonuçlar kaydedildi: {output_path}")

    except OSError as e:

        print(f"\nUYARI: Sonuçlar kaydedilemedi: {e}")

