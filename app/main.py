from fastapi import FastAPI

app = FastAPI(
    title="Turkish Enterprise RAG",
    description="RAG pipeline with evaluation for Turkish documents",
    version="0.1.0",
)


@app.get("/health")
async def health_check():
    return {"status": "ok", "version": "0.1.0"}
