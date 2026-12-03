"""FastAPI backend.  Run:  uvicorn app.api:app --reload

Auth is relaxed: a valid X-API-Key header still selects its role, otherwise DEFAULT_ROLE is used.
"""
import json
import logging
from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI, File, Form, Header, HTTPException, Request, UploadFile
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field, field_validator

from . import config, ingest, rag
from .providers import ModelError
from .retrieval import Retriever

log = logging.getLogger("api")
state: dict = {}

DEFAULT_ROLE = "admin" 


@asynccontextmanager
async def lifespan(app: FastAPI):
    stats = ingest.index_all(config.DEFAULT_CONFIG) 
    log.info("index ready: %s", stats)
    state["retriever"] = Retriever(ingest.get_vectorstore(ingest.collection_name(config.DEFAULT_CONFIG)))
    yield


app = FastAPI(title="NTU Knowledge Assistant", version="1.0", lifespan=lifespan)


def current_role(x_api_key: str | None = Header(default=None)) -> str:
    return config.load_api_keys().get(x_api_key or "", DEFAULT_ROLE)


class AskRequest(BaseModel):
    question: str = Field(min_length=3, max_length=config.MAX_QUESTION_CHARS)
    top_k: int = Field(default=4, ge=1, le=10)
    mode: str = Field(default="hybrid", pattern="^(dense|keyword|hybrid)$")
    category: str | None = Field(default=None, max_length=80)
    source: str | None = Field(default=None, max_length=200)
    include_outdated: bool = False
    min_score: float | None = Field(default=None, ge=0.0, le=1.0)

    @field_validator("question")
    @classmethod
    def not_blank(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("Question must not be blank.")
        return v


@app.exception_handler(ModelError)
async def model_error_handler(_: Request, exc: ModelError):
    log.error("model error: %s", exc) 
    return JSONResponse(status_code=502, content={"detail": "The language model service is unavailable. Try again."})


@app.exception_handler(ValueError)
async def value_error_handler(_: Request, exc: ValueError):
    return JSONResponse(status_code=422, content={"detail": str(exc)})


@app.get("/health")
def health():
    r = state.get("retriever")
    return {"status": "ok" if r else "starting", "chunks_indexed": len(r.chunks) if r else 0,
            "chunk_config": config.DEFAULT_CONFIG, "llm": f"{config.LLM_PROVIDER}:{config.CHAT_MODEL}",
            "embeddings": f"{config.EMBED_PROVIDER}:{config.EMBED_MODEL}"}


@app.post("/ask")
def ask(req: AskRequest, role: str = Depends(current_role)):
    return rag.ask(req.question, state["retriever"], role=role, mode=req.mode, k=req.top_k,
                   category=req.category, source=req.source,
                   include_outdated=req.include_outdated, min_score=req.min_score)


@app.get("/sources")
def sources(role: str = Depends(current_role)):
    """Only documents this role may access are listed (restricted ones are not even named)."""
    from .retrieval import allowed_levels

    df = ingest.read_metadata()
    df = df[df["access_level"].isin(allowed_levels(role))]
    cols = ["filename", "category", "version", "effective_date", "access_level", "status", "source_url"]
    return {"role": role, "count": len(df), "sources": df[cols].to_dict("records")}


@app.post("/upload")
def upload(file: UploadFile = File(...), category: str = Form(..., max_length=80),
           version: str = Form(..., max_length=40), effective_date: str = Form(...),
           access_level: str = Form("public"), source_url: str = Form("", max_length=500),
           role: str = Depends(current_role)):
    if role not in config.UPLOAD_ROLES:
        raise HTTPException(status_code=403, detail="Your role may not upload documents.")
    if access_level not in config.ROLE_ACCESS[role]:
        raise HTTPException(status_code=403, detail="You cannot upload documents above your own access level.")
    content = file.file.read(config.MAX_UPLOAD_MB * 1024 * 1024 + 1)
    if len(content) > config.MAX_UPLOAD_MB * 1024 * 1024:
        raise HTTPException(status_code=413, detail=f"File exceeds {config.MAX_UPLOAD_MB} MB.")
    stats = ingest.save_upload(content, file.filename or "upload", category, version,
                               effective_date, access_level, source_url)  
    state["retriever"].refresh()  
    return stats


@app.get("/metrics")
def metrics(_: str = Depends(current_role)):
    path = config.RESULTS_DIR / "metrics.json"
    if not path.exists():
        raise HTTPException(status_code=404, detail="No evaluation results yet. Run: python -m app.evaluate full")
    return json.loads(path.read_text(encoding="utf-8"))