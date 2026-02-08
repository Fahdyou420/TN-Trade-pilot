import os
import time
import json
import re
from typing import Any, Dict, List, Optional, Tuple

import requests
from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel, Field, ValidationError


# ----------------------------
# Config (ENV)
# ----------------------------
QDRANT_URL = os.getenv("QDRANT_URL", "http://market-qdrant:6333").rstrip("/")
QDRANT_COLLECTION = os.getenv("QDRANT_COLLECTION", "cmf_docs")

OLLAMA_URL = os.getenv("OLLAMA_URL", "http://host.docker.internal:11434").rstrip("/")
EMBED_MODEL = os.getenv("EMBED_MODEL", "nomic-embed-text")
CHAT_MODEL = os.getenv("CHAT_MODEL", "myllama3")

TOP_K = int(os.getenv("TOP_K", "8"))
SCORE_THRESHOLD = float(os.getenv("SCORE_THRESHOLD", "0.0"))
CONTEXT_MAX_CHUNKS = int(os.getenv("CONTEXT_MAX_CHUNKS", "6"))
CONTEXT_MAX_CHARS = int(os.getenv("CONTEXT_MAX_CHARS", "12000"))

REQUEST_TIMEOUT_S = int(os.getenv("REQUEST_TIMEOUT_S", "120"))
EMBED_TIMEOUT_S = int(os.getenv("EMBED_TIMEOUT_S", "120"))
QDRANT_TIMEOUT_S = int(os.getenv("QDRANT_TIMEOUT_S", "60"))

PAYLOAD_TEXT_KEYS = os.getenv("PAYLOAD_TEXT_KEYS", "text,chunk_text,content").split(",")
PAYLOAD_URL_KEYS = os.getenv("PAYLOAD_URL_KEYS", "url,source_url").split(",")
PAYLOAD_TITLE_KEYS = os.getenv("PAYLOAD_TITLE_KEYS", "title,doc_title").split(",")
PAYLOAD_DOCID_KEYS = os.getenv("PAYLOAD_DOCID_KEYS", "doc_id,docid").split(",")

APP_NAME = os.getenv("APP_NAME", "market-rag-api")


# ----------------------------
# Models
# ----------------------------
class SearchRequest(BaseModel):
    query: str = Field(..., min_length=1)
    top_k: int = Field(default=TOP_K, ge=1, le=50)


class SearchHit(BaseModel):
    score: float
    point_id: Any
    payload: Dict[str, Any]


class SearchResponse(BaseModel):
    collection: str
    qdrant_url: str
    top_k: int
    hits: List[SearchHit]


class AskRequest(BaseModel):
    question: str = Field(..., min_length=1)
    top_k: int = Field(default=TOP_K, ge=1, le=50)
    max_chunks: int = Field(default=CONTEXT_MAX_CHUNKS, ge=1, le=20)


class SourceItem(BaseModel):
    idx: int
    title: Optional[str] = None
    url: Optional[str] = None
    doc_id: Optional[Any] = None
    score: float
    excerpt: str


class AskResponse(BaseModel):
    question: str
    answer: str
    sources: List[SourceItem]
    meta: Dict[str, Any]


# ----------------------------
# Helpers
# ----------------------------
def _first_present(payload: Dict[str, Any], keys: List[str]) -> Optional[Any]:
    for k in keys:
        k = (k or "").strip()
        if not k:
            continue
        if k in payload and payload[k] not in (None, ""):
            return payload[k]
    return None


def _clean_text(s: str) -> str:
    s = s or ""
    s = re.sub(r"\s+\n", "\n", s)
    s = re.sub(r"\n{3,}", "\n\n", s)
    s = re.sub(r"[ \t]{2,}", " ", s)
    return s.strip()


def _truncate(s: str, n: int) -> str:
    s = s or ""
    if len(s) <= n:
        return s
    return s[:n].rstrip() + "…"


async def parse_body_any(request: Request) -> Dict[str, Any]:
    """
    Robust body parsing for PowerShell quirks:
    - Accept JSON in utf-8/utf-16/utf-8-sig etc
    - Accept x-www-form-urlencoded
    """
    ctype = (request.headers.get("content-type") or "").lower()

    # Form fallback (PowerShell sometimes sends hashtables like query=test&top_k=1)
    if "application/x-www-form-urlencoded" in ctype or "multipart/form-data" in ctype:
        form = await request.form()
        return dict(form)

    raw = await request.body()
    if not raw:
        raise HTTPException(status_code=400, detail="Empty request body")

    # Try multiple decodings then json.loads
    for enc in ("utf-8", "utf-8-sig", "utf-16", "utf-16-le", "utf-16-be"):
        try:
            s = raw.decode(enc)
            return json.loads(s)
        except Exception:
            continue

    raise HTTPException(status_code=400, detail="There was an error parsing the body (invalid JSON/encoding)")


# ----------------------------
# Ollama client
# ----------------------------
def ollama_embed(text: str) -> List[float]:
    payload = {"model": EMBED_MODEL, "prompt": text}

    # /api/embeddings
    try:
        r = requests.post(f"{OLLAMA_URL}/api/embeddings", json=payload, timeout=EMBED_TIMEOUT_S)
        if r.status_code == 200:
            data = r.json()
            emb = data.get("embedding", [])
            if isinstance(emb, list) and emb:
                return emb
    except Exception:
        pass

    # /api/embed fallback
    r = requests.post(f"{OLLAMA_URL}/api/embed", json=payload, timeout=EMBED_TIMEOUT_S)
    r.raise_for_status()
    data = r.json()

    emb = data.get("embedding")
    if isinstance(emb, list) and emb:
        return emb

    embs = data.get("embeddings")
    if isinstance(embs, list) and embs and isinstance(embs[0], list):
        return embs[0]

    raise HTTPException(status_code=502, detail=f"Ollama embed returned unexpected response keys={list(data.keys())}")


def ollama_generate(prompt: str, system: str) -> str:
    payload = {"model": CHAT_MODEL, "prompt": prompt, "system": system, "stream": False}
    r = requests.post(f"{OLLAMA_URL}/api/generate", json=payload, timeout=REQUEST_TIMEOUT_S)
    r.raise_for_status()
    data = r.json()
    return (data.get("response") or "").strip()


# ----------------------------
# Qdrant client
# ----------------------------
def qdrant_search(vector: List[float], top_k: int) -> List[Dict[str, Any]]:
    body = {"vector": vector, "limit": top_k, "with_payload": True, "with_vectors": False}
    r = requests.post(
        f"{QDRANT_URL}/collections/{QDRANT_COLLECTION}/points/search",
        json=body,
        timeout=QDRANT_TIMEOUT_S,
    )
    r.raise_for_status()
    return (r.json().get("result", []) or [])


def qdrant_collection_info() -> Dict[str, Any]:
    r = requests.get(f"{QDRANT_URL}/collections/{QDRANT_COLLECTION}", timeout=QDRANT_TIMEOUT_S)
    r.raise_for_status()
    return r.json()


# ----------------------------
# Prompting
# ----------------------------
SYSTEM_PROMPT = """You are a Tunisian financial market investor guide and advisor.
Rules:
- Use ONLY the provided sources context (CMF/BVMT documents).
- If the answer is not supported by sources, say you don't know and ask for more context.
- Always include citations like [1], [2] referencing the provided source list.
- Be clear, structured, and practical. Do NOT invent numbers.
- Respond in the same language as the user's question (French/Arabic/English).
"""


def build_context_and_sources(points: List[Dict[str, Any]], max_chunks: int) -> Tuple[str, List[SourceItem]]:
    sources: List[SourceItem] = []
    ctx_parts: List[str] = []

    used = 0
    total_chars = 0

    for p in points:
        score = float(p.get("score", 0.0) or 0.0)
        if score < SCORE_THRESHOLD:
            continue

        payload = p.get("payload") or {}
        text = _first_present(payload, PAYLOAD_TEXT_KEYS)
        if not isinstance(text, str):
            text = ""
        text = _clean_text(text)
        if not text:
            continue

        url = _first_present(payload, PAYLOAD_URL_KEYS)
        title = _first_present(payload, PAYLOAD_TITLE_KEYS)
        doc_id = _first_present(payload, PAYLOAD_DOCID_KEYS)

        used += 1
        idx = used

        sources.append(
            SourceItem(
                idx=idx,
                title=str(title) if title is not None else None,
                url=str(url) if url is not None else None,
                doc_id=doc_id,
                score=score,
                excerpt=_truncate(text, 600),
            )
        )

        chunk_block = [
            f"[SOURCE {idx}]",
            f"TITLE: {title}" if title else "TITLE: (unknown)",
            f"URL: {url}" if url else "URL: (unknown)",
            f"CONTENT:\n{text}",
        ]
        chunk_str = "\n".join(chunk_block).strip()

        if total_chars + len(chunk_str) > CONTEXT_MAX_CHARS:
            remaining = max(0, CONTEXT_MAX_CHARS - total_chars)
            if remaining > 500:
                chunk_str = chunk_str[:remaining] + "\n…(truncated)"
                ctx_parts.append(chunk_str)
            break

        ctx_parts.append(chunk_str)
        total_chars += len(chunk_str)

        if used >= max_chunks:
            break

    return "\n\n".join(ctx_parts).strip(), sources


def build_user_prompt(question: str, context: str, sources: List[SourceItem]) -> str:
    src_lines = []
    for s in sources:
        src_lines.append(f"[{s.idx}] {s.title or '(unknown title)'} — {s.url or '(unknown url)'}")

    return f"""QUESTION:
{question}

SOURCES LIST (cite using [1], [2], ...):
{chr(10).join(src_lines)}

SOURCES CONTEXT:
{context}

INSTRUCTIONS:
- Answer using only the context above.
- Cite sources like [1], [2] at the end of claims.
- If context is insufficient, say what is missing.
"""


# ----------------------------
# FastAPI app
# ----------------------------
app = FastAPI(title=APP_NAME, version="1.1.0")


@app.get("/health")
def health():
    ok = True
    details: Dict[str, Any] = {
        "qdrant_url": QDRANT_URL,
        "collection": QDRANT_COLLECTION,
        "ollama_url": OLLAMA_URL,
        "embed_model": EMBED_MODEL,
        "chat_model": CHAT_MODEL,
    }

    try:
        r = requests.get(f"{OLLAMA_URL}/api/tags", timeout=15)
        details["ollama_tags_status"] = r.status_code
        if r.status_code == 200:
            details["ollama_models"] = [m.get("name") for m in (r.json().get("models") or [])]
        else:
            ok = False
    except Exception as e:
        ok = False
        details["ollama_error"] = str(e)

    try:
        info = qdrant_collection_info()
        details["qdrant_status"] = info.get("result", {}).get("status")
        details["qdrant_points_count"] = info.get("result", {}).get("points_count")
    except Exception as e:
        ok = False
        details["qdrant_error"] = str(e)

    return {"status": "ok" if ok else "degraded", "details": details}


@app.post("/search", response_model=SearchResponse)
async def search(request: Request):
    data = await parse_body_any(request)
    try:
        req = SearchRequest.model_validate(data)
    except ValidationError as ve:
        raise HTTPException(status_code=422, detail=json.loads(ve.json()))

    try:
        emb = ollama_embed(req.query)
    except Exception as e:
        raise HTTPException(status_code=502, detail=f"Ollama embed failed: {e}")

    try:
        points = qdrant_search(emb, req.top_k)
    except Exception as e:
        raise HTTPException(status_code=502, detail=f"Qdrant search failed: {e}")

    hits: List[SearchHit] = []
    for p in points:
        hits.append(
            SearchHit(
                score=float(p.get("score", 0.0) or 0.0),
                point_id=p.get("id"),
                payload=p.get("payload") or {},
            )
        )

    return SearchResponse(
        collection=QDRANT_COLLECTION,
        qdrant_url=QDRANT_URL,
        top_k=req.top_k,
        hits=hits,
    )


@app.post("/ask", response_model=AskResponse)
async def ask(request: Request):
    t0 = time.time()
    data = await parse_body_any(request)

    try:
        req = AskRequest.model_validate(data)
    except ValidationError as ve:
        raise HTTPException(status_code=422, detail=json.loads(ve.json()))

    try:
        emb = ollama_embed(req.question)
    except Exception as e:
        raise HTTPException(status_code=502, detail=f"Ollama embed failed: {e}")

    try:
        points = qdrant_search(emb, req.top_k)
    except Exception as e:
        raise HTTPException(status_code=502, detail=f"Qdrant search failed: {e}")

    context, sources = build_context_and_sources(points, max_chunks=req.max_chunks)

    if not context.strip():
        return AskResponse(
            question=req.question,
            answer="I couldn't find relevant indexed context to answer from. Try rephrasing your question or increase top_k.",
            sources=[],
            meta={
                "top_k": req.top_k,
                "max_chunks": req.max_chunks,
                "retrieved_points": len(points),
                "used_sources": 0,
                "elapsed_ms": int((time.time() - t0) * 1000),
            },
        )

    prompt = build_user_prompt(req.question, context, sources)

    try:
        answer = ollama_generate(prompt=prompt, system=SYSTEM_PROMPT)
    except Exception as e:
        raise HTTPException(status_code=502, detail=f"Ollama generate failed: {e}")

    return AskResponse(
        question=req.question,
        answer=answer,
        sources=sources,
        meta={
            "top_k": req.top_k,
            "max_chunks": req.max_chunks,
            "retrieved_points": len(points),
            "used_sources": len(sources),
            "elapsed_ms": int((time.time() - t0) * 1000),
        },
    )
