"""
CMF Indexer -> Postgres (cmf_docs + cmf_doc_text) -> Qdrant vectors
Embeddings via Ollama (nomic-embed-text).

Key fixes:
- Qdrant point IDs are UUIDs (valid).
- Text sanitization to avoid Ollama crashes on weird control chars.
- Retries + fallback embedding (shortened chunk) when Ollama returns 500.
- Stores index status in cmf_docs.meta: index_status, indexed_at, index_error.
- Optional cleanup of old points per doc on reindex.
"""

import os
import re
import json
import time
import uuid
import hashlib
import argparse
from datetime import datetime
from typing import Dict, List, Tuple, Optional

import requests
import psycopg2


# ----------------------------
# ENV / Config
# ----------------------------
DB_HOST = os.getenv("DB_HOST", "market-postgres")
DB_PORT = int(os.getenv("DB_PORT", "5432"))
DB_NAME = os.getenv("DB_NAME", "market")
DB_USER = os.getenv("DB_USER", "market")
DB_PASS = os.getenv("DB_PASS", "market")

QDRANT_URL = os.getenv("QDRANT_URL", "http://market-qdrant:6333")
COLLECTION = os.getenv("QDRANT_COLLECTION", "cmf_docs")

OLLAMA_URL = os.getenv("OLLAMA_URL", "http://ollama-local:11434")
EMBED_MODEL = os.getenv("EMBED_MODEL", "nomic-embed-text")

# Chunking defaults
CHUNK_MAX_CHARS = int(os.getenv("CHUNK_MAX_CHARS", "1800"))
CHUNK_OVERLAP_CHARS = int(os.getenv("CHUNK_OVERLAP_CHARS", "200"))
BATCH_SIZE = int(os.getenv("BATCH_SIZE", "32"))
MIN_TEXT_LEN = int(os.getenv("MIN_TEXT_LEN", "50"))

HTTP_TIMEOUT = int(os.getenv("HTTP_TIMEOUT", "45"))
EMBED_RETRIES = int(os.getenv("EMBED_RETRIES", "4"))
EMBED_BACKOFF_S = float(os.getenv("EMBED_BACKOFF_S", "1.2"))

USER_AGENT = os.getenv("USER_AGENT", "tma-cmf-indexer/1.0")
HEADERS = {"User-Agent": USER_AGENT}


# ----------------------------
# DB helpers
# ----------------------------
def db_conn():
    return psycopg2.connect(
        host=DB_HOST, port=DB_PORT, dbname=DB_NAME, user=DB_USER, password=DB_PASS
    )


def ensure_meta_column():
    # Make sure meta exists in cmf_docs
    with db_conn() as conn, conn.cursor() as cur:
        cur.execute("ALTER TABLE cmf_docs ADD COLUMN IF NOT EXISTS meta JSONB NOT NULL DEFAULT '{}'::jsonb;")
        conn.commit()


def mark_doc_status(doc_id: int, status: str, err: Optional[str] = None):
    payload = {"index_status": status, "indexed_at": datetime.utcnow().isoformat() + "Z"}
    if err:
        payload["index_error"] = err[:2000]

    with db_conn() as conn, conn.cursor() as cur:
        cur.execute(
            "UPDATE cmf_docs SET meta = COALESCE(meta,'{}'::jsonb) || %s::jsonb WHERE id=%s;",
            (json.dumps(payload), doc_id),
        )
        conn.commit()


def clear_doc_status(doc_id: int):
    with db_conn() as conn, conn.cursor() as cur:
        cur.execute(
            """
            UPDATE cmf_docs
            SET meta = COALESCE(meta,'{}'::jsonb) - 'indexed_at' - 'index_status' - 'index_error'
            WHERE id=%s;
            """,
            (doc_id,),
        )
        conn.commit()


def fetch_docs(limit: int, force: bool) -> List[Tuple[int, str, str, str, str, int]]:
    """
    Returns:
      (id, url, title, file_type, text, text_len)
    """
    where_force = ""
    if not force:
        # index if NOT ok
        where_force = "AND COALESCE(d.meta->>'index_status','') <> 'ok'"

    sql = f"""
      SELECT d.id, d.url, COALESCE(d.title,''), d.file_type, t.text, length(t.text) AS text_len
      FROM cmf_docs d
      JOIN cmf_doc_text t ON t.doc_id=d.id
      WHERE d.file_type IN ('pdf','xlsx')
        AND length(t.text) >= %s
        {where_force}
      ORDER BY d.id ASC
      LIMIT %s;
    """

    with db_conn() as conn, conn.cursor() as cur:
        cur.execute(sql, (MIN_TEXT_LEN, limit))
        return cur.fetchall()


# ----------------------------
# Text cleaning / chunking
# ----------------------------
_ctrl_re = re.compile(r"[\x00-\x08\x0B\x0C\x0E-\x1F\x7F]")
_ws_re = re.compile(r"\s+")

def sanitize_text(s: str) -> str:
    if not s:
        return ""
    # remove NUL + control chars that sometimes crash embedding servers
    s = _ctrl_re.sub(" ", s)
    # normalize whitespace
    s = _ws_re.sub(" ", s).strip()
    return s


def chunk_text(text: str, max_chars: int, overlap: int) -> List[str]:
    text = text.strip()
    if not text:
        return []
    if len(text) <= max_chars:
        return [text]

    chunks = []
    start = 0
    while start < len(text):
        end = min(len(text), start + max_chars)
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end >= len(text):
            break
        start = max(0, end - overlap)
    return chunks


# ----------------------------
# Ollama embeddings
# ----------------------------
def ollama_embed(prompt: str) -> List[float]:
    """
    Tries /api/embeddings first (works in your setup), falls back to /api/embed if needed.
    """
    prompt = sanitize_text(prompt)
    if not prompt:
        return []

    # Prefer /api/embeddings
    url1 = OLLAMA_URL.rstrip("/") + "/api/embeddings"
    url2 = OLLAMA_URL.rstrip("/") + "/api/embed"

    last_err = None

    for attempt in range(1, EMBED_RETRIES + 1):
        try:
            r = requests.post(
                url1,
                headers=HEADERS,
                json={"model": EMBED_MODEL, "prompt": prompt},
                timeout=HTTP_TIMEOUT,
            )
            if r.status_code == 404:
                # fallback endpoint
                r = requests.post(
                    url2,
                    headers=HEADERS,
                    json={"model": EMBED_MODEL, "input": prompt},
                    timeout=HTTP_TIMEOUT,
                )

            r.raise_for_status()
            data = r.json()

            # /api/embeddings -> {"embedding":[...]}
            if "embedding" in data and isinstance(data["embedding"], list):
                return data["embedding"]

            # /api/embed -> {"embeddings":[[...]]} or {"data":[{"embedding":[...]}]}
            if "embeddings" in data and data["embeddings"]:
                return data["embeddings"][0]
            if "data" in data and data["data"] and "embedding" in data["data"][0]:
                return data["data"][0]["embedding"]

            raise RuntimeError(f"Unexpected embedding response keys: {list(data.keys())}")

        except Exception as e:
            last_err = f"{type(e).__name__}:{str(e)[:300]}"
            # backoff
            time.sleep(EMBED_BACKOFF_S * attempt)

    raise RuntimeError(last_err or "embedding_failed")


def embed_with_fallback(chunk: str) -> Tuple[List[float], Dict]:
    """
    If embedding fails (esp HTTP 500), retry with a smaller sanitized snippet.
    Returns (vector, meta)
    """
    meta = {"fallback_used": False}
    try:
        v = ollama_embed(chunk)
        return v, meta
    except Exception as e:
        meta["fallback_used"] = True
        meta["fallback_error"] = str(e)[:500]

    # fallback: shorter input (still meaningful)
    short = sanitize_text(chunk)[:600]
    if not short:
        return [], {"fallback_used": True, "fallback_error": "empty_after_sanitize"}

    v = ollama_embed(short)
    return v, {"fallback_used": True, "fallback_truncated_chars": 600}


# ----------------------------
# Qdrant
# ----------------------------
def qdrant_request(method: str, path: str, payload: Optional[Dict] = None) -> Dict:
    url = QDRANT_URL.rstrip("/") + path
    r = requests.request(
        method,
        url,
        headers={**HEADERS, "Content-Type": "application/json"},
        data=json.dumps(payload) if payload is not None else None,
        timeout=HTTP_TIMEOUT,
    )
    r.raise_for_status()
    return r.json() if r.content else {}


def ensure_collection(vector_size: int):
    # Create collection if missing
    try:
        qdrant_request("GET", f"/collections/{COLLECTION}")
        return
    except Exception:
        pass

    body = {
        "vectors": {"size": vector_size, "distance": "Cosine"}
    }
    qdrant_request("PUT", f"/collections/{COLLECTION}", body)


def delete_doc_points(doc_id: int):
    # Delete by filter on payload.doc_id
    body = {
        "filter": {
            "must": [
                {"key": "doc_id", "match": {"value": doc_id}}
            ]
        }
    }
    qdrant_request("POST", f"/collections/{COLLECTION}/points/delete?wait=true", body)


def upsert_points(points: List[Dict]):
    body = {"points": points}
    qdrant_request("PUT", f"/collections/{COLLECTION}/points?wait=true", body)


def count_points() -> int:
    info = qdrant_request("GET", f"/collections/{COLLECTION}")
    return int(info["result"].get("points_count", 0))


def stable_point_uuid(doc_id: int, chunk_idx: int) -> str:
    # UUID v5 with stable namespace from doc_id
    ns = uuid.UUID("12345678-1234-5678-1234-567812345678")
    return str(uuid.uuid5(ns, f"{doc_id}:{chunk_idx}"))


# ----------------------------
# Indexing
# ----------------------------
def index_docs(limit: int, force: bool, sleep_s: float, cleanup_old_doc_points: bool, batch_size: int,
              chunk_max_chars: int, chunk_overlap_chars: int) -> Dict:
    ensure_meta_column()

    docs = fetch_docs(limit=limit, force=force)

    scanned_docs = 0
    indexed_docs = 0
    skipped_docs = 0
    errors = 0
    upserted_points = 0

    # Warm up embedding once (reduces first-call failures)
    try:
        _ = ollama_embed("warmup")
    except Exception:
        pass

    # Determine vector size
    dim = len(ollama_embed("hello"))
    ensure_collection(dim)

    for (doc_id, url, title, file_type, text, text_len) in docs:
        try:
            clean = sanitize_text(text)
            if len(clean) < MIN_TEXT_LEN:
                scanned_docs += 1
                mark_doc_status(doc_id, "skipped", "text_too_short_after_sanitize")
                skipped_docs += 1
                continue

            if cleanup_old_doc_points and force:
                delete_doc_points(doc_id)

            chunks = chunk_text(clean, max_chars=chunk_max_chars, overlap=chunk_overlap_chars)
            if not chunks:
                scanned_docs += 1
                mark_doc_status(doc_id, "skipped", "no_chunks")
                skipped_docs += 1
                continue

            # Build points with embeddings
            batch: List[Dict] = []
            chunk_idx = 0

            for chunk in chunks:
                vec, emeta = embed_with_fallback(chunk)
                if not vec:
                    # if still no vector, skip this chunk
                    chunk_idx += 1
                    continue

                pid = stable_point_uuid(doc_id, chunk_idx)
                payload = {
                    "doc_id": doc_id,
                    "chunk_idx": chunk_idx,
                    "url": url,
                    "title": title,
                    "file_type": file_type,
                    "text": chunk,
                    "text_sha1": hashlib.sha1(chunk.encode("utf-8", errors="ignore")).hexdigest(),
                    "embed_model": EMBED_MODEL,
                    **({"embed_fallback": emeta} if emeta.get("fallback_used") else {}),
                }

                batch.append({"id": pid, "vector": vec, "payload": payload})
                chunk_idx += 1

                if len(batch) >= batch_size:
                    upsert_points(batch)
                    upserted_points += len(batch)
                    batch = []
                    if sleep_s:
                        time.sleep(sleep_s)

            if batch:
                upsert_points(batch)
                upserted_points += len(batch)

            mark_doc_status(doc_id, "ok", None)
            indexed_docs += 1

        except Exception as e:
            errors += 1
            mark_doc_status(doc_id, "error", f"{type(e).__name__}:{str(e)[:900]}")
            # continue indexing remaining docs

    return {
        "status": "ok",
        "collection": COLLECTION,
        "qdrant_url": QDRANT_URL,
        "embed_model": EMBED_MODEL,
        "scanned_docs": len(docs),
        "indexed_docs": indexed_docs,
        "skipped_docs": skipped_docs,
        "upserted_points": upserted_points,
        "errors": errors,
        "collection_points_count": count_points(),
        "chunk_max_chars": chunk_max_chars,
        "chunk_overlap_chars": chunk_overlap_chars,
        "batch_size": batch_size,
        "cleanup_old_doc_points": cleanup_old_doc_points,
    }


def debug_doc(doc_id: int) -> Dict:
    with db_conn() as conn, conn.cursor() as cur:
        cur.execute("""
          SELECT d.id, d.url, d.title, d.file_type, t.text, length(t.text)
          FROM cmf_docs d
          JOIN cmf_doc_text t ON t.doc_id=d.id
          WHERE d.id=%s;
        """, (doc_id,))
        row = cur.fetchone()

    if not row:
        return {"status": "not_found", "doc_id": doc_id}

    _id, url, title, ft, text, tl = row
    clean = sanitize_text(text or "")
    sample = clean[:1200]

    # try embedding sample
    try:
        v = ollama_embed(sample[:600])
        return {
            "status": "ok",
            "doc_id": _id,
            "file_type": ft,
            "text_len": tl,
            "clean_len": len(clean),
            "sample_chars": len(sample),
            "embed_dim": len(v),
            "url": url,
            "title": title,
        }
    except Exception as e:
        return {
            "status": "error",
            "doc_id": _id,
            "file_type": ft,
            "text_len": tl,
            "clean_len": len(clean),
            "sample_chars": len(sample),
            "embed_error": f"{type(e).__name__}:{str(e)[:400]}",
            "url": url,
            "title": title,
        }


# ----------------------------
# CLI
# ----------------------------
def main():
    parser = argparse.ArgumentParser(description="CMF -> Qdrant indexer (Ollama embeddings).")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("index", help="Index cmf_docs into Qdrant.")
    p.add_argument("--limit", type=int, default=2000)
    p.add_argument("--force", action="store_true", help="Reindex even if meta.index_status=ok")
    p.add_argument("--sleep", type=float, default=0.0, help="Sleep between batches to reduce load")
    p.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    p.add_argument("--chunk-max-chars", type=int, default=CHUNK_MAX_CHARS)
    p.add_argument("--chunk-overlap-chars", type=int, default=CHUNK_OVERLAP_CHARS)
    p.add_argument("--cleanup-old-doc-points", action="store_true", default=True)

    d = sub.add_parser("debug-doc", help="Debug embedding for a specific doc_id.")
    d.add_argument("--id", type=int, required=True)

    args = parser.parse_args()

    if args.cmd == "index":
        res = index_docs(
            limit=args.limit,
            force=args.force,
            sleep_s=args.sleep,
            cleanup_old_doc_points=bool(args.cleanup_old_doc_points),
            batch_size=args.batch_size,
            chunk_max_chars=args.chunk_max_chars,
            chunk_overlap_chars=args.chunk_overlap_chars,
        )
        print(json.dumps(res, ensure_ascii=False, indent=2))

    elif args.cmd == "debug-doc":
        res = debug_doc(args.id)
        print(json.dumps(res, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
