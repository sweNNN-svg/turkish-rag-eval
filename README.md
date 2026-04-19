# Turkish Enterprise RAG — with Evaluation Built In

> A production RAG pipeline for Turkish enterprise documents that measures its own quality on every query. Built to answer the question most RAG demos avoid: *is it actually working?*

![Turkish RAG Evaluation Dashboard — live Grafana view of faithfulness, answer relevancy, and latency across chunking strategies](docs/images/grafana-dashboard.png)

## The Problem

Turkish enterprise documents — HR policies, compliance manuals, IT runbooks — are a common RAG use case in TR. But most implementations ship without any answer to two questions:

1. **Is the answer grounded in the source, or did the model hallucinate?**
2. **Does the answer actually address what was asked?**

In production, you find out when a user complains. By then, trust is gone.

This project treats evaluation as a first-class part of the pipeline, not an afterthought. Every query is scored automatically. Every score is persisted. Every trend is visible.

## How It Works

```
PDF/DOCX Upload  →  Chunker (fixed | semantic)  →  Qdrant
                                                      ↓
User Query  →  LangChain Retriever  →  Claude  →  RAGAS Evaluator
                                                      ↓
                                          PostgreSQL  →  Grafana
```

Two scores run on every response:

| Metric | What it catches |
|--------|-----------------|
| **Faithfulness** | Hallucination — claims not supported by retrieved chunks |
| **Answer Relevancy** | Off-topic or evasive responses |

RAGAS computes both **without ground-truth labels**, so they work in production, not just on a test set.

## What I Found: Fixed vs Semantic Chunking

A 50-query benchmark on Turkish enterprise policy documents, run through both chunking strategies. Results from the live Grafana dashboard:

| Strategy | Faithfulness | Answer Relevancy | Avg Latency |
|----------|:---:|:---:|:---:|
| **Fixed** | **0.60** | 0.28 | ~5.0s |
| Semantic | 0.48 | 0.32 | ~7.0s |

**The counter-intuitive finding:** Fixed chunking produced *higher* faithfulness than semantic — the opposite of the usual assumption. Three likely reasons, specific to Turkish:

- **Agglutinative morphology penalizes aggressive splitting.** Turkish sentences carry meaning in suffix chains. Semantic chunkers tuned on English cut at sentence boundaries that, in Turkish, strip context needed for grounding.
- **Chunk overlap in the fixed strategy preserves cross-boundary claims.** Key statements sit in multiple chunks and survive retrieval.
- **Semantic boundary detection is noisier in Turkish.** The segmenter sometimes treats dependent clauses as standalone, producing chunks that read fine but lack the main clause's subject.

**Answer relevancy is low across both (~0.3).** Two contributing factors: the benchmark queries include intentionally vague and adversarial prompts, and RAGAS relevancy punishes responses that hedge or cite sources instead of answering directly — both common behaviors for a grounded Turkish model. This is a signal to investigate, not a failure mode — exactly the kind of thing the dashboard exists to surface.

**Implication:** For Turkish enterprise content, "semantic is better" doesn't hold automatically. You need to measure before you choose. That's the whole argument for this project.

## Turkish-Specific Notes

- **Embedding model:** `nomic-embed-text` (768 dim) via Ollama — self-hosted, no external API calls for embeddings. Chosen for deployment simplicity and cost; not optimized for Turkish. A dedicated multilingual model (e.g. `multilingual-e5-large` or `paraphrase-multilingual-mpnet-base-v2`) is likely to improve faithfulness further, and is on the roadmap.
- **Chunking sensitivity:** Turkish's agglutinative structure means sentence boundaries carry more semantic weight than in English. A single suffix can flip a clause's meaning. Semantic chunking tuned on English benchmarks often over-segments Turkish, while fixed-window chunking with overlap preserves surrounding context — which shows up in the faithfulness numbers above.
- **RAGAS behavior in Turkish:** Metrics are computed via Claude. Turkish prompts to RAGAS work out of the box, though Turkish punctuation edge cases (e.g., apostrophes in proper nouns like *İstanbul'da*) occasionally confuse the faithfulness judge.

## Quick Start

```bash
git clone https://github.com/sweNNN-svg/turkish-rag-eval
cd turkish-rag-eval
cp .env.example .env      # add your ANTHROPIC_API_KEY
docker compose up
```

- API: http://localhost:8001/docs
- Grafana: http://localhost:3001

Drop a PDF, ask a question, watch the metrics land in Grafana within seconds.

## API

```bash
# Ingest a document
curl -X POST http://localhost:8001/ingest \
  -F "file=@policy.pdf" \
  -F "collection_name=hr_policies" \
  -F "chunking_strategy=semantic"

# Ask a question
curl -X POST http://localhost:8001/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "Veri güvenliği politikası nedir?", "collection_name": "hr_policies"}'

# Health check
curl http://localhost:8001/health
```

## Tech Stack

| Layer | Choice |
|-------|--------|
| API | FastAPI + Pydantic |
| Orchestration | LangChain |
| Vector Store | Qdrant |
| LLM | Anthropic Claude |
| Evaluation | RAGAS |
| Storage | PostgreSQL |
| Observability | Grafana |
| Infrastructure | Docker Compose |
| CI | GitHub Actions |

## Design Decisions

**Why Qdrant over Chroma?** Qdrant supports production-grade filtering, payload indexing, and horizontal scaling. Chroma is fine for prototypes; Qdrant is what I'd ship.

**Why RAGAS?** Reference-free metrics. No ground truth labels needed — the same evaluation runs in staging and in production, on real traffic.

**Why benchmark both chunking strategies?** Chunk boundaries directly shape retrieval quality. I didn't want to assume one was better for Turkish — so I measured. The table above is the result, and it surprised me.

**Why persist eval results in PostgreSQL?** Longitudinal analysis. You can track quality drift over time, compare model versions, and fire Grafana alerts when faithfulness drops below a threshold.

## Roadmap

- [ ] Hybrid search (BM25 + dense) with cross-encoder re-ranking
- [ ] LangFuse tracing for per-query cost and latency breakdown
- [ ] Context precision + recall metrics (currently faithfulness + relevancy only)
- [ ] Swap `nomic-embed-text` for a Turkish-optimized embedding model and benchmark against MTEB-TR
- [ ] Investigate low answer-relevancy signal — prompt engineering vs metric tuning

## Project Structure

```
turkish-rag-eval/
├── .github/
│   ├── workflows/
│   │   └── ci.yml              # GitHub Actions: lint + test
│   └── pull_request_template.md
├── app/
│   ├── chain.py                # LangChain RAG pipeline
│   ├── config.py               # Pydantic settings
│   ├── database.py             # PostgreSQL persistence
│   ├── evaluator.py            # RAGAS integration
│   ├── ingest.py               # PDF/DOCX parser + chunking
│   ├── main.py                 # FastAPI endpoints
│   ├── models.py               # Request/response schemas
│   └── vectorstore.py          # Qdrant integration
├── data/sample_docs/
│   └── ornek_politika.txt      # Turkish sample policy document
├── docker/
│   └── grafana/
│       ├── dashboards/
│       │   └── rag_eval.json   # Pre-provisioned dashboard
│       └── provisioning/       # Datasource + dashboard config
├── scripts/
│   └── compare_chunking.py     # The benchmark that produced the table above
├── tests/
├── .coderabbit.yaml
├── .env.example
├── Dockerfile
├── docker-compose.yml
├── pyproject.toml
└── requirements.txt
```

## Author

**Emre Hacımustafaoğlu** — Data & AI Infrastructure Engineer, Trabzon
[LinkedIn](https://www.linkedin.com/in/emre-hacimustafaoglu/) · [GitHub](https://github.com/sweNNN-svg)

Built while transitioning from data engineering into LLM systems. Feedback and issues welcome — especially from anyone working on Turkish NLP or production RAG.
