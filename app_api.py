from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException

import step_1_config as cfg
from rag_service import ChatRequest, SearchRequest, service


@asynccontextmanager
async def lifespan(_: FastAPI):
    service.initialize(force_rebuild=False)
    yield


app = FastAPI(title="RAG API", version="2.0.0", lifespan=lifespan)


@app.get("/")
def root():
    return {
        "message": "RAG API is running",
        "docs": "/docs",
    }


@app.get("/health")
def health():
    try:
        return service.health()
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e)) from e


@app.post("/search")
def search(req: SearchRequest):
    try:
        return service.search(req)
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e)) from e


@app.post("/chat")
def chat(req: ChatRequest):
    try:
        return service.chat(req)
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e)) from e


@app.post("/reload")
def reload_index():
    try:
        return service.reload()
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e)) from e


@app.get("/config")
def get_config():
    return {
        "model_name": cfg.MODEL_NAME,
        "embedding_model": cfg.EMBEDDING_MODEL_NAME,
        "runtime_config": cfg.runtime_config,
    }
