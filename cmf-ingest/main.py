import os
import re
import time
import hashlib
from urllib.parse import urljoin, urlparse
from typing import List

import requests
from bs4 import BeautifulSoup
from pypdf import PdfReader
from tqdm import tqdm


QDRANT_URL = os.getenv("QDRANT_URL", "http://market-qdrant:6333").rstrip("/")
QDRANT_COLLECTION = os.getenv("QDRANT_COLLECTION", "cmf_docs")
OLLAMA_URL = os.getenv("OLLAMA_URL", "http://ollama-local:11434").rstrip("/")
EMBED_MODEL = os.getenv("EMBED_MODEL", "nomic-embed-text")

CMF_BASE_URL = os.getenv("CMF_BASE_URL", "https://www.cmf.tn").rstrip("/")
CMF_SEED_URLS = os.getenv("CMF_SEED_URLS", "").strip()

CHUNK_CHARS = int(os.getenv("CHUNK_CHARS", "1200"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "200"))
MAX_PDFS = int(os.getenv("MAX_PDFS", "400"))
REQUEST_TIMEOUT_S = int(os.getenv("REQUEST_TIMEOUT_S", "60"))

DATA_DIR = os.getenv("DATA_DIR", "/data")
PDF_DIR = os.path.join(DATA_DIR, "pdfs")

UA = "tma-cmf-ingest/1.0"


def sess() -> requests.Session:
    s = requests.Session()
    s.headers.update({"User-Agent": UA})
    return s


def post_json(url: str, payload: dict, timeout: int = REQUEST_TIMEOUT_S) -> dict:
    r = sess().post(url, json=payload, timeout=timeout)
    r.raise_for_status()
    return r.json() if r.text.strip() else {}


def qdrant_collection_exists() -> bool:
    try:
        r = sess().get(f"{QDRANT_URL}/collections/{QDRANT_COLLECTION}", timeout=20)
        return r.status_code == 200
    except Exception:
        return False


def qdrant_create_collection(vector_size: int = 768) -> None:
    payload = {"vectors": {"size": vector_size, "distance": "Cosine"}, "on_disk_payload": True}
    r = sess().put(f"{QDRANT_URL}/collections/{QDRANT_COLLECTION}", json=payload, timeout=60)
    if r.status_code not in (200, 201):
        r.raise_for_status()


def qdrant_count_points() -> int:
    r = sess().get(f"{QDRANT_URL}/collections/{QDRANT_COLLECTION}", timeout=20)
    r.raise_for_status()
    return int(r.json()["result"].get("points_count", 0))


def ollama_embed(text: str) -> List[float]:
    payload = {"model": EMBED_MODEL, "prompt": text}
    r = sess().post(f"{OLLAMA_URL}/api/embeddings", json=payload, timeout=120)
    r.raise_for_status()
    data = r.json()
    emb = data.get("embedding")
    if not emb or not isinstance(emb, list):
        raise RuntimeError(f"Bad embedding response: {data}")
    return emb


def ensure_dirs():
    os.makedirs(PDF_DIR, exist_ok=True)


def normalize_spaces(s: str) -> str:
    s = re.sub(r"[ \t]+", " ", s)
    s = re.sub(r"\n{3,}", "\n\n", s)
    return s.strip()


def chunk_text(text: str, chunk_chars: int, overlap: int) -> List[str]:
    text = normalize_spaces(text)
    if len(text) <= chunk_chars:
        return [text] if text else []
    chunks = []
    start = 0
    while start < len(text):
        end = min(len(text), start + chunk_chars)
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end >= len(text):
            break
        start = max(0, end - overlap)
    return chunks


def fetch_html(url: str) -> str:
    r = sess().get(url, timeout=REQUEST_TIMEOUT_S)
    r.raise_for_status()
    return r.text


def extract_pdf_links(page_url: str) -> List[str]:
    html = fetch_html(page_url)
    soup = BeautifulSoup(html, "lxml")
    links = []
    for a in soup.select("a[href]"):
        href = (a.get("href") or "").strip()
        if not href:
            continue
        full = urljoin(page_url, href)
        if ".pdf" in full.lower() and full.startswith(CMF_BASE_URL):
            links.append(full)
    seen = set()
    out = []
    for u in links:
        if u not in seen:
            seen.add(u)
            out.append(u)
    return out


def crawl(seed_urls: List[str], max_pdfs: int) -> List[str]:
    pdfs = []
    for seed in seed_urls:
        try:
            found = extract_pdf_links(seed)
            for u in found:
                if u not in pdfs:
                    pdfs.append(u)
                if len(pdfs) >= max_pdfs:
                    return pdfs
        except Exception as e:
            print(f"[WARN] seed failed: {seed} -> {e}")
    return pdfs[:max_pdfs]


def safe_filename(url: str) -> str:
    parsed = urlparse(url)
    base = os.path.basename(parsed.path) or "doc.pdf"
    base = re.sub(r"[^A-Za-z0-9._-]+", "_", base)
    if not base.lower().endswith(".pdf"):
        base += ".pdf"
    h = hashlib.sha1(url.encode("utf-8")).hexdigest()[:10]
    return f"{h}_{base}"


def download(url: str, dst: str) -> None:
    tmp = dst + ".part"
    with sess().get(url, stream=True, timeout=REQUEST_TIMEOUT_S) as r:
        r.raise_for_status()
        with open(tmp, "wb") as f:
            for chunk in r.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    f.write(chunk)
    os.replace(tmp, dst)


def pdf_to_text(pdf_path: str) -> str:
    reader = PdfReader(pdf_path)
    parts = []
    for page in reader.pages:
        try:
            t = page.extract_text() or ""
        except Exception:
            t = ""
        if t.strip():
            parts.append(t)
    return normalize_spaces("\n\n".join(parts))


def point_id(url: str, idx: int) -> int:
    h = hashlib.sha1(f"{url}::chunk::{idx}".encode("utf-8")).digest()
    return int.from_bytes(h[:8], "big", signed=False)


def qdrant_upsert(points: List[dict]) -> None:
    post_json(f"{QDRANT_URL}/collections/{QDRANT_COLLECTION}/points?wait=true", {"points": points}, timeout=120)


def main():
    ensure_dirs()

    seed_urls = [s.strip() for s in CMF_SEED_URLS.split(";") if s.strip()]
    if not seed_urls:
        seed_urls = [
            f"{CMF_BASE_URL}/documentation/guides",
            f"{CMF_BASE_URL}/textes-reglementaires",
            f"{CMF_BASE_URL}/publications/bulletin-officiel",
        ]

    print("[INFO] Qdrant:", QDRANT_URL)
    print("[INFO] Collection:", QDRANT_COLLECTION)
    print("[INFO] Ollama:", OLLAMA_URL)
    print("[INFO] Embed model:", EMBED_MODEL)
    print("[INFO] Seeds:", seed_urls)

    if not qdrant_collection_exists():
        print("[INFO] Creating collection...")
        qdrant_create_collection(vector_size=768)

    before = qdrant_count_points()
    print(f"[INFO] Points before: {before}")

    print("[INFO] Crawling PDF links...")
    pdf_urls = crawl(seed_urls, MAX_PDFS)
    print(f"[INFO] Found {len(pdf_urls)} PDFs")

    batch = []
    batch_size = 64
    ingested = 0

    for url in tqdm(pdf_urls, desc="PDFs"):
        try:
            fn = safe_filename(url)
            local_path = os.path.join(PDF_DIR, fn)

            if not os.path.exists(local_path) or os.path.getsize(local_path) < 1024:
                download(url, local_path)

            text = pdf_to_text(local_path)
            if not text or len(text) < 200:
                continue

            chunks = chunk_text(text, CHUNK_CHARS, CHUNK_OVERLAP)
            if not chunks:
                continue

            title = os.path.basename(urlparse(url).path)

            for i, chunk in enumerate(chunks):
                vec = ollama_embed(chunk)

                batch.append({
                    "id": point_id(url, i),
                    "vector": vec,
                    "payload": {
                        "url": url,
                        "title": title,
                        "chunk_idx": i,
                        "text": chunk,
                        "file_type": "pdf",
                        "source": "cmf",
                        "ingested_at": int(time.time()),
                    },
                })
                ingested += 1

                if len(batch) >= batch_size:
                    qdrant_upsert(batch)
                    batch = []

        except Exception as e:
            print(f"[WARN] failed {url}: {e}")

    if batch:
        qdrant_upsert(batch)

    after = qdrant_count_points()
    print(f"[INFO] Points after: {after}")
    print(f"[INFO] Ingested chunks: {ingested}")
    print("[DONE]")


if __name__ == "__main__":
    main()
