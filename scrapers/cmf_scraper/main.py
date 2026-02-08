"""
CMF Crawler + Ingester (LOCAL, Docker-friendly)

What it does:
- Crawl ONLY the CMF sections you gave as seeds
- Download linked PDFs + save HTML snapshots
- (Optional) Download linked XLSX (valeurs liquidatives / stats) if --include-xlsx
- Extract text from PDFs (no OCR) + store raw+parsed in Postgres
- Extract table-like text from XLSX (if enabled) + store raw+parsed in Postgres
- Write logs to /logs/cmf_scraper.log (mounted to ./logs)

CLI:
- crawl:           python main.py crawl --max-pages 60 --max-docs 120
- crawl + xlsx:    python main.py crawl --max-pages 60 --max-docs 120 --include-xlsx --max-xlsx 200
- reextract-low:   python main.py reextract-low --threshold 300 --limit 80 --redownload
- reextract-xlsx:  python main.py reextract-xlsx --threshold 200 --limit 80 --redownload
- repair-mislabeled: python main.py repair-mislabeled --limit 500 --redownload

Notes:
- Dedupes PDF/XLSX ingestion inside the same run.
- Handles broken/404 gracefully (won't crash the whole run).
"""

import os
import re
import json
import time
import hashlib
import logging
import argparse
from typing import Dict, List, Optional, Set, Tuple
from urllib.parse import urljoin, urlparse, urlunparse, parse_qs

import requests
import psycopg2
from bs4 import BeautifulSoup

import pdfplumber
from pypdf import PdfReader

import openpyxl


# ----------------------------
# Config (ENV)
# ----------------------------
DB_HOST = os.getenv("DB_HOST", "market-postgres")
DB_PORT = int(os.getenv("DB_PORT", "5432"))
DB_NAME = os.getenv("DB_NAME", "market")
DB_USER = os.getenv("DB_USER", "market")
DB_PASS = os.getenv("DB_PASS", "market")

DATA_ROOT = os.getenv("DATA_ROOT", "/data")
LOG_DIR = os.getenv("LOG_DIR", "/logs")

RAW_DIR = os.path.join(DATA_ROOT, "raw", "cmf")
RAW_PDF_DIR = os.path.join(RAW_DIR, "pdf")
RAW_XLSX_DIR = os.path.join(RAW_DIR, "xlsx")
RAW_HTML_DIR = os.path.join(RAW_DIR, "html")
RAW_BIN_DIR = os.path.join(RAW_DIR, "bin")

DEFAULT_SEEDS = [
    "https://www.cmf.tn/?q=avis-et-d-cisions-du-cmf",
    "https://www.cmf.tn/?q=rapport-annuel-du-cmf",
    "https://www.cmf.tn/indicateurs-d-activit-",
    "https://www.cmf.tn/valeurs-liquidatives-des-titres-opcvm",
]

ALLOWED_DOMAIN = "cmf.tn"

BLACKLIST_Q_PREFIXES = {
    "calendar-created", "Contact", "faq-page", "rss.xml",
    "presentation-du-cmf", "missions-du-cmf",
}

BLACKLIST_PATHS = {
    "/contact",
    "/formulaires",
}

SESSION_HEADERS = {
    "User-Agent": "tma-cmf-scraper/1.2 (local; docker)",
    # reduces content-length mismatch issues vs compressed transfer
    "Accept-Encoding": "identity",
}


# ----------------------------
# Logging
# ----------------------------
os.makedirs(LOG_DIR, exist_ok=True)
os.makedirs(RAW_PDF_DIR, exist_ok=True)
os.makedirs(RAW_XLSX_DIR, exist_ok=True)
os.makedirs(RAW_HTML_DIR, exist_ok=True)
os.makedirs(RAW_BIN_DIR, exist_ok=True)

logger = logging.getLogger("cmf_scraper")
logger.setLevel(logging.INFO)

fmt = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")
fh = logging.FileHandler(os.path.join(LOG_DIR, "cmf_scraper.log"), encoding="utf-8")
fh.setFormatter(fmt)
logger.addHandler(fh)

sh = logging.StreamHandler()
sh.setFormatter(fmt)
logger.addHandler(sh)


# ----------------------------
# Helpers
# ----------------------------
def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()

def safe_filename_from_url(url: str) -> str:
    return sha256_bytes(url.encode("utf-8"))[:16]

def normalize_url(url: str) -> str:
    p = urlparse(url)
    p = p._replace(fragment="")
    return urlunparse(p)

def is_allowed_domain(url: str) -> bool:
    try:
        host = urlparse(url).netloc.lower()
        return host.endswith(ALLOWED_DOMAIN)
    except Exception:
        return False

def is_pdf_url(url: str) -> bool:
    u = url.lower()
    return u.endswith(".pdf") or ".pdf?" in u

def is_xlsx_url(url: str) -> bool:
    u = url.lower()
    return u.endswith(".xlsx") or ".xlsx?" in u

def looks_like_html_response(content_type: str) -> bool:
    ct = (content_type or "").lower()
    return ("text/html" in ct) or ("application/xhtml" in ct)

def extract_visible_text_from_html(html: str) -> str:
    soup = BeautifulSoup(html, "lxml")
    for tag in soup(["script", "style", "noscript"]):
        tag.decompose()
    text = soup.get_text(separator="\n")
    lines = [ln.strip() for ln in text.splitlines()]
    lines = [ln for ln in lines if ln]
    return "\n".join(lines).strip()

def guess_title_from_url(url: str) -> str:
    p = urlparse(url).path
    base = p.split("/")[-1] or p.strip("/").split("/")[-1]
    return base or url

def should_enqueue_page(url: str) -> bool:
    if not is_allowed_domain(url):
        return False

    u = normalize_url(url)

    if is_pdf_url(u) or is_xlsx_url(u):
        return False

    if u.startswith("mailto:") or u.startswith("tel:"):
        return False

    path = urlparse(u).path.lower().rstrip("/")
    if path in BLACKLIST_PATHS:
        return False

    qs = parse_qs(urlparse(u).query or "")
    if "q" in qs and qs["q"]:
        q = qs["q"][0]
        for pref in BLACKLIST_Q_PREFIXES:
            if q.lower().startswith(pref.lower()):
                return False
        return True

    if path in ["", "/"]:
        return False
    return True


def sniff_file_type(url: str, content_type: str, b: bytes) -> str:
    """
    Decide real file type using magic bytes + Content-Type + URL hints.
    Returns: 'pdf' | 'xlsx' | 'zip' | 'html' | 'bin'
    """
    u = (url or "").lower()
    ct = (content_type or "").lower().split(";", 1)[0].strip()
    sig = b[:8] if b else b""

    # Magic bytes win
    if sig.startswith(b"%PDF-"):
        return "pdf"
    if sig.startswith(b"PK\x03\x04"):
        # if server says spreadsheet OR url hints
        if ("spreadsheetml.sheet" in ct) or ("ms-excel" in ct) or u.endswith(".xlsx") or ".xlsx?" in u:
            return "xlsx"
        return "zip"

    # Content-type hints (fallback)
    if ct == "application/pdf":
        return "pdf"
    if ("spreadsheetml.sheet" in ct) or ("ms-excel" in ct):
        return "xlsx"
    if ("text/html" in ct) or ("application/xhtml" in ct):
        return "html"

    # URL hints (last resort)
    if is_pdf_url(u):
        return "pdf"
    if is_xlsx_url(u):
        return "xlsx"

    return "bin"


def build_local_path(url: str, file_type: str) -> str:
    stem = safe_filename_from_url(url)
    if file_type == "pdf":
        return os.path.join(RAW_PDF_DIR, f"{stem}.pdf")
    if file_type == "xlsx":
        return os.path.join(RAW_XLSX_DIR, f"{stem}.xlsx")
    if file_type == "html":
        return os.path.join(RAW_HTML_DIR, f"{stem}.html")
    # zip/bin -> bin folder
    ext = "zip" if file_type == "zip" else "bin"
    return os.path.join(RAW_BIN_DIR, f"{stem}.{ext}")


# ----------------------------
# DB
# ----------------------------
def db_conn():
    return psycopg2.connect(
        host=DB_HOST, port=DB_PORT, dbname=DB_NAME, user=DB_USER, password=DB_PASS
    )

def ensure_schema():
    with db_conn() as conn, conn.cursor() as cur:
        cur.execute("""
        CREATE TABLE IF NOT EXISTS cmf_docs (
          id BIGSERIAL PRIMARY KEY,
          url TEXT UNIQUE NOT NULL,
          title TEXT,
          doc_date DATE,
          file_type TEXT NOT NULL,         -- 'pdf' | 'xlsx' | 'html' | 'zip' | 'bin'
          local_path TEXT NOT NULL,
          sha256 TEXT,
          downloaded_at TIMESTAMPTZ NOT NULL DEFAULT now(),
          meta JSONB NOT NULL DEFAULT '{}'::jsonb
        );
        """)
        cur.execute("CREATE INDEX IF NOT EXISTS idx_cmf_docs_date ON cmf_docs(doc_date);")

        cur.execute("""
        CREATE TABLE IF NOT EXISTS cmf_doc_text (
          doc_id BIGINT PRIMARY KEY REFERENCES cmf_docs(id) ON DELETE CASCADE,
          extracted_at TIMESTAMPTZ NOT NULL DEFAULT now(),
          text TEXT NOT NULL,
          meta JSONB NOT NULL DEFAULT '{}'::jsonb
        );
        """)
        cur.execute("CREATE INDEX IF NOT EXISTS idx_cmf_doc_text_doc_id ON cmf_doc_text(doc_id);")
    logger.info("DB schema ensured: cmf_docs, cmf_doc_text")

def upsert_doc(url: str, title: Optional[str], file_type: str, local_path: str,
               sha256: Optional[str], meta: Dict) -> int:
    """
    IMPORTANT: file_type must be updated on conflict (otherwise mislabels never get corrected).
    """
    with db_conn() as conn, conn.cursor() as cur:
        cur.execute("""
        INSERT INTO cmf_docs(url, title, file_type, local_path, sha256, meta)
        VALUES (%s, %s, %s, %s, %s, %s::jsonb)
        ON CONFLICT (url) DO UPDATE SET
          title = COALESCE(EXCLUDED.title, cmf_docs.title),
          file_type = EXCLUDED.file_type,
          local_path = EXCLUDED.local_path,
          sha256 = COALESCE(EXCLUDED.sha256, cmf_docs.sha256),
          downloaded_at = now(),
          meta = cmf_docs.meta || EXCLUDED.meta
        RETURNING id;
        """, (url, title, file_type, local_path, sha256, json.dumps(meta)))
        return cur.fetchone()[0]

def upsert_text(doc_id: int, text: str, meta: Dict):
    with db_conn() as conn, conn.cursor() as cur:
        cur.execute("""
        INSERT INTO cmf_doc_text(doc_id, text, meta)
        VALUES (%s, %s, %s::jsonb)
        ON CONFLICT (doc_id) DO UPDATE SET
          text = EXCLUDED.text,
          extracted_at = now(),
          meta = cmf_doc_text.meta || EXCLUDED.meta;
        """, (doc_id, text, json.dumps(meta)))

def get_low_text_candidates(threshold: int, limit: int) -> List[Tuple[int, str]]:
    with db_conn() as conn, conn.cursor() as cur:
        cur.execute("""
        SELECT d.id, d.url
        FROM cmf_docs d
        JOIN cmf_doc_text t ON t.doc_id = d.id
        WHERE d.file_type='pdf'
          AND length(t.text) < %s
          AND COALESCE(d.meta->>'download_error','') <> 'http_404'
        ORDER BY length(t.text) ASC, d.id ASC
        LIMIT %s;
        """, (threshold, limit))
        return cur.fetchall()

def get_low_xlsx_candidates(threshold: int, limit: int) -> List[Tuple[int, str]]:
    with db_conn() as conn, conn.cursor() as cur:
        cur.execute("""
        SELECT d.id, d.url
        FROM cmf_docs d
        JOIN cmf_doc_text t ON t.doc_id = d.id
        WHERE d.file_type='xlsx'
          AND length(t.text) < %s
          AND COALESCE(d.meta->>'download_error','') <> 'http_404'
        ORDER BY length(t.text) ASC, d.id ASC
        LIMIT %s;
        """, (threshold, limit))
        return cur.fetchall()

def get_pdf_docs(limit: int) -> List[Tuple[int, str, str, str]]:
    with db_conn() as conn, conn.cursor() as cur:
        cur.execute("""
        SELECT id, url, title, local_path
        FROM cmf_docs
        WHERE file_type='pdf'
        ORDER BY id ASC
        LIMIT %s;
        """, (limit,))
        return cur.fetchall()


# ----------------------------
# PDF extraction
# ----------------------------
def pdf_to_text(path: str) -> Tuple[str, Dict]:
    extraction_meta = {"method": None, "warnings": []}
    text_chunks: List[str] = []

    try:
        extraction_meta["method"] = "pdfplumber"
        with pdfplumber.open(path) as pdf:
            for page in pdf.pages:
                t = page.extract_text() or ""
                if t.strip():
                    text_chunks.append(t.strip())
        return "\n\n".join(text_chunks).strip(), extraction_meta
    except Exception as e:
        extraction_meta["warnings"].append(f"pdfplumber_fail:{type(e).__name__}:{str(e)[:200]}")
        logger.warning(f"PDF EXTRACT WARNING (pdfplumber): path={path} err={e}")

    try:
        extraction_meta["method"] = "pypdf"
        text_chunks = []
        reader = PdfReader(path)
        for page in reader.pages:
            t = page.extract_text() or ""
            if t.strip():
                text_chunks.append(t.strip())
        return "\n\n".join(text_chunks).strip(), extraction_meta
    except Exception as e:
        extraction_meta["warnings"].append(f"pypdf_fail:{type(e).__name__}:{str(e)[:200]}")
        logger.warning(f"PDF EXTRACT FAIL (pypdf): path={path} err={e}")
        return "", extraction_meta


# ----------------------------
# XLSX extraction
# ----------------------------
def xlsx_to_text(path: str, max_rows: int = 2000, max_cols: int = 50) -> Tuple[str, Dict]:
    meta = {"method": "openpyxl", "max_rows": max_rows, "max_cols": max_cols, "truncated": False, "sheets": []}
    lines: List[str] = []

    try:
        wb = openpyxl.load_workbook(path, read_only=True, data_only=True)
        for sheet_name in wb.sheetnames:
            ws = wb[sheet_name]
            meta["sheets"].append(sheet_name)
            lines.append(f"[SHEET]\t{sheet_name}")

            row_count = 0
            for row in ws.iter_rows(values_only=True):
                row_count += 1
                if row_count > max_rows:
                    meta["truncated"] = True
                    lines.append("[TRUNCATED]\tmax_rows_reached")
                    break

                cells = []
                for c in row[:max_cols]:
                    if c is None:
                        cells.append("")
                    else:
                        s = str(c).strip()
                        s = re.sub(r"\s+", " ", s)
                        cells.append(s)
                if any(cells):
                    lines.append("\t".join(cells))

        return "\n".join(lines).strip(), meta

    except Exception as e:
        meta["error"] = f"{type(e).__name__}:{str(e)[:200]}"
        logger.warning(f"XLSX EXTRACT FAIL: path={path} err={e}")
        return "", meta


# ----------------------------
# HTTP download
# ----------------------------
def http_get_bytes(url: str, timeout: int = 60, retries: int = 3) -> Tuple[Optional[bytes], Dict]:
    sess = requests.Session()
    sess.headers.update(SESSION_HEADERS)

    last_err = None
    meta: Dict = {
        "url": url,
        "http_status": None,
        "content_type": None,
        "content_length": None,
        "content_encoding": None,
        "transfer_encoding": None,
    }

    try:
        r_head = sess.head(url, allow_redirects=True, timeout=timeout)
        meta["http_status"] = r_head.status_code
        meta["content_type"] = r_head.headers.get("content-type", "")
        meta["content_length"] = r_head.headers.get("content-length", None)
        meta["content_encoding"] = r_head.headers.get("content-encoding", None)
        meta["transfer_encoding"] = r_head.headers.get("transfer-encoding", None)
    except Exception:
        pass

    for attempt in range(1, retries + 1):
        try:
            r = sess.get(url, allow_redirects=True, timeout=timeout, stream=True)
            meta["http_status"] = r.status_code
            meta["content_type"] = r.headers.get("content-type", meta.get("content_type", "")) or ""
            meta["content_length"] = r.headers.get("content-length", meta.get("content_length", None))
            meta["content_encoding"] = r.headers.get("content-encoding", meta.get("content_encoding", None))
            meta["transfer_encoding"] = r.headers.get("transfer-encoding", meta.get("transfer_encoding", None))

            if r.status_code == 404:
                last_err = "http_404"
                logger.warning(f"DOWNLOAD RETRY: url={url} attempt={attempt} err=http_404")
                time.sleep(1.0)
                continue

            r.raise_for_status()

            chunks = []
            for chunk in r.iter_content(chunk_size=1024 * 256):
                if chunk:
                    chunks.append(chunk)

            b = b"".join(chunks)
            meta["bytes"] = len(b)

            # Only enforce content-length if not encoded/chunked
            cl = None
            try:
                cl = int(meta["content_length"]) if meta.get("content_length") else None
            except Exception:
                cl = None

            is_chunked = (meta.get("transfer_encoding") or "").lower() == "chunked"
            is_encoded = bool(meta.get("content_encoding"))

            if (cl is not None) and (not is_chunked) and (not is_encoded) and (len(b) != cl):
                last_err = "downloaded_incomplete_content_length_mismatch"
                logger.warning(f"DOWNLOAD RETRY (incomplete): url={url} bytes={len(b)} expected={cl} attempt={attempt}")
                time.sleep(1.0)
                continue

            # If server returns HTML (common for errors), retry
            if looks_like_html_response(meta.get("content_type", "")) and len(b) < 5_000_000:
                last_err = "got_html_instead_of_file"
                logger.warning(f"DOWNLOAD RETRY (html): url={url} attempt={attempt}")
                time.sleep(1.0)
                continue

            meta["download_ok"] = True
            return b, meta

        except Exception as e:
            last_err = f"exception:{type(e).__name__}:{str(e)[:200]}"
            logger.warning(f"DOWNLOAD RETRY (exception): url={url} attempt={attempt} err={e}")
            time.sleep(1.0)

    meta["download_ok"] = False
    meta["last_err"] = last_err
    return None, meta


# ----------------------------
# Ingest (generic)
# ----------------------------
def ingest_file(url: str, title_hint: Optional[str] = None, force_redownload: bool = False) -> Tuple[bool, Optional[int], str, str]:
    """
    Downloads once, sniffs true type, stores to correct folder, extracts when supported.
    Returns: (ok, doc_id, reason, file_type)
    """
    url = normalize_url(url)

    existing_path = None
    if not force_redownload:
        with db_conn() as conn, conn.cursor() as cur:
            cur.execute("SELECT local_path FROM cmf_docs WHERE url=%s;", (url,))
            row = cur.fetchone()
            if row:
                existing_path = row[0]

    file_bytes: Optional[bytes] = None
    download_meta: Dict = {}

    if existing_path and os.path.exists(existing_path):
        local_path = existing_path
        download_meta = {"reused_existing_file": True, "content_type": None}
        with open(local_path, "rb") as f:
            file_bytes = f.read()
        sniffed = sniff_file_type(url, "", file_bytes)
    else:
        file_bytes, download_meta = http_get_bytes(url, timeout=60, retries=3)
        if file_bytes is None:
            # store failure with a best-effort path (bin)
            local_path = build_local_path(url, "bin")
            doc_id = upsert_doc(
                url=url,
                title=title_hint or guess_title_from_url(url),
                file_type="bin",
                local_path=local_path,
                sha256=None,
                meta={"download_error": download_meta.get("last_err", "failed_after_retries")}
            )
            upsert_text(doc_id, "", {"extraction": "none", "reason": "download_failed", "download_meta": download_meta})
            logger.error(f"INGEST FAIL (download): doc_id={doc_id} url={url} reason={download_meta.get('last_err')}")
            return False, doc_id, "download_failed", "bin"

        sniffed = sniff_file_type(url, download_meta.get("content_type", "") or "", file_bytes)

    # compute correct path for sniffed type
    correct_path = build_local_path(url, sniffed)

    # If reused file but stored under wrong path/extension, move it
    if existing_path and os.path.exists(existing_path) and (os.path.abspath(existing_path) != os.path.abspath(correct_path)):
        os.makedirs(os.path.dirname(correct_path), exist_ok=True)
        try:
            os.replace(existing_path, correct_path)
            logger.info(f"MOVED FILE: from={existing_path} to={correct_path} sniffed={sniffed}")
        except Exception as e:
            # if move fails, we still continue using existing_path
            logger.warning(f"FAILED MOVE FILE: from={existing_path} to={correct_path} err={e}")
            correct_path = existing_path

    # If downloaded now, write to correct path
    if (not existing_path) or (not os.path.exists(correct_path)):
        os.makedirs(os.path.dirname(correct_path), exist_ok=True)
        with open(correct_path, "wb") as f:
            f.write(file_bytes)

    doc_id = upsert_doc(
        url=url,
        title=title_hint or guess_title_from_url(url),
        file_type=sniffed,
        local_path=correct_path,
        sha256=sha256_bytes(file_bytes),
        meta={"download": download_meta, "sniffed_type": sniffed}
    )

    # extract
    if sniffed == "pdf":
        text, extract_meta = pdf_to_text(correct_path)
        upsert_text(doc_id, text, {"extraction": "pdf", "extract_meta": extract_meta})
        logger.info(f"INGESTED PDF: doc_id={doc_id} url={url} text_len={len(text)}")
        return True, doc_id, "ok", "pdf"

    if sniffed == "xlsx":
        text, extract_meta = xlsx_to_text(correct_path)
        upsert_text(doc_id, text, {"extraction": "xlsx", "extract_meta": extract_meta})
        logger.info(f"INGESTED XLSX: doc_id={doc_id} url={url} text_len={len(text)}")
        return True, doc_id, "ok", "xlsx"

    # unsupported kinds: keep bytes in storage, but no extraction
    upsert_text(doc_id, "", {"extraction": "none", "reason": "unsupported_type", "sniffed_type": sniffed})
    logger.warning(f"INGESTED UNSUPPORTED: doc_id={doc_id} url={url} type={sniffed}")
    return True, doc_id, "unsupported_type", sniffed


def ingest_pdf(url: str, title_hint: Optional[str] = None, force_redownload: bool = False) -> Tuple[bool, Optional[int], str, str]:
    # kept for compatibility: it will still sniff and reroute
    return ingest_file(url, title_hint=title_hint, force_redownload=force_redownload)

def ingest_xlsx(url: str, title_hint: Optional[str] = None, force_redownload: bool = False) -> Tuple[bool, Optional[int], str, str]:
    # kept for compatibility: it will still sniff and reroute
    return ingest_file(url, title_hint=title_hint, force_redownload=force_redownload)


def ingest_html(url: str, html: str, title_hint: Optional[str] = None) -> Tuple[bool, int]:
    url = normalize_url(url)
    local_path = os.path.join(RAW_HTML_DIR, f"{safe_filename_from_url(url)}.html")
    with open(local_path, "w", encoding="utf-8") as f:
        f.write(html)

    text = extract_visible_text_from_html(html)
    doc_id = upsert_doc(
        url=url,
        title=title_hint or None,
        file_type="html",
        local_path=local_path,
        sha256=sha256_bytes(html.encode("utf-8")),
        meta={"snapshot": "html"}
    )
    upsert_text(doc_id, text, {"extraction": "html", "source_url": url})
    logger.info(f"INGESTED HTML: doc_id={doc_id} url={url} text_len={len(text)}")
    return True, doc_id


# ----------------------------
# Crawl
# ----------------------------
def fetch_html(url: str, timeout: int = 30) -> Optional[str]:
    sess = requests.Session()
    sess.headers.update(SESSION_HEADERS)
    r = sess.get(url, allow_redirects=True, timeout=timeout)
    r.raise_for_status()
    return r.text

def extract_links(base_url: str, html: str) -> Tuple[Set[str], Set[str], Set[str], Optional[str]]:
    soup = BeautifulSoup(html, "lxml")
    title = (soup.title.get_text(" ", strip=True) if soup.title else None)

    page_links: Set[str] = set()
    pdf_links: Set[str] = set()
    xlsx_links: Set[str] = set()

    for a in soup.find_all("a", href=True):
        href = (a.get("href") or "").strip()
        if not href:
            continue

        abs_url = normalize_url(urljoin(base_url, href))
        if not is_allowed_domain(abs_url):
            continue

        anchor = (a.get_text(" ", strip=True) or "").lower()

        # URL-based first
        if is_pdf_url(abs_url):
            pdf_links.add(abs_url)
            continue
        if is_xlsx_url(abs_url):
            xlsx_links.add(abs_url)
            continue

        # Text-based hinting (safe: ingestion validates magic bytes anyway)
        if ("xlsx" in anchor) or ("excel" in anchor) or re.search(r"\bxls\b", anchor):
            xlsx_links.add(abs_url)
            continue
        if re.search(r"\bpdf\b", anchor):
            pdf_links.add(abs_url)
            continue

        # Otherwise treat as navigable page
        if should_enqueue_page(abs_url):
            page_links.add(abs_url)

    return page_links, pdf_links, xlsx_links, title


def crawl_and_ingest(seeds: List[str], max_pages: int, max_docs: int, include_xlsx: bool, max_xlsx: int, sleep_s: float = 0.2) -> Dict:
    queue: List[str] = [normalize_url(s) for s in seeds]
    seen_pages: Set[str] = set()
    seen_files: Set[str] = set()

    pages_fetched = 0
    pdf_ingested = 0
    xlsx_ingested = 0
    files_attempted = 0

    for s in seeds:
        try:
            html = fetch_html(s)
            ingest_html(s, html)
        except Exception as e:
            logger.error(f"FAILED SEED HTML {s}: {e}")

    while queue and pages_fetched < max_pages and files_attempted < max_docs:
        page_url = normalize_url(queue.pop(0))
        if page_url in seen_pages:
            continue
        seen_pages.add(page_url)

        try:
            logger.info(f"FETCH PAGE: {page_url}")
            html = fetch_html(page_url)
            pages_fetched += 1

            page_links, pdf_links, xlsx_links, title = extract_links(page_url, html)
            ingest_html(page_url, html, title_hint=title)

            # PDFs (but ingest() will sniff and reroute if not actually PDF)
            for pdf_url in sorted(pdf_links):
                if files_attempted >= max_docs:
                    break
                if pdf_url in seen_files:
                    continue
                seen_files.add(pdf_url)

                ok, _, _, kind = ingest_pdf(pdf_url, title_hint=None, force_redownload=False)
                files_attempted += 1
                if ok and kind == "pdf":
                    pdf_ingested += 1
                elif ok and kind == "xlsx":
                    xlsx_ingested += 1

            # XLSX links only if user opted in (still sniffed/validated)
            if include_xlsx and xlsx_ingested < max_xlsx:
                for xlsx_url in sorted(xlsx_links):
                    if xlsx_ingested >= max_xlsx:
                        break
                    if xlsx_url in seen_files:
                        continue
                    seen_files.add(xlsx_url)

                    ok, _, _, kind = ingest_xlsx(xlsx_url, title_hint=None, force_redownload=False)
                    if ok and kind == "xlsx":
                        xlsx_ingested += 1

            for u in page_links:
                if u not in seen_pages:
                    queue.append(u)

            time.sleep(sleep_s)

        except requests.HTTPError as e:
            logger.error(f"FAILED PAGE {page_url}: {e}")
        except Exception as e:
            logger.error(f"FAILED PAGE {page_url}: {e}")

    return {
        "status": "ok",
        "seed_urls": seeds,
        "allowed_domain": ALLOWED_DOMAIN,
        "pages_fetched": pages_fetched,
        "files_attempted": files_attempted,
        "pdf_ingested": pdf_ingested,
        "xlsx_ingested": xlsx_ingested,
        "max_pages": max_pages,
        "max_docs": max_docs,
        "include_xlsx": bool(include_xlsx),
        "max_xlsx": max_xlsx,
    }


def reextract_low(threshold: int, limit: int, redownload: bool) -> Dict:
    candidates = get_low_text_candidates(threshold=threshold, limit=limit)
    updated = 0
    failed = 0
    rerouted = 0

    for doc_id, url in candidates:
        try:
            ok, _, reason, kind = ingest_pdf(url, title_hint=None, force_redownload=redownload)
            if ok:
                updated += 1
                if kind != "pdf":
                    rerouted += 1
            else:
                failed += 1
                logger.error(f"REEXTRACT FAIL: doc_id={doc_id} url={url} err={reason}")
        except Exception as e:
            failed += 1
            logger.error(f"REEXTRACT EXCEPTION: doc_id={doc_id} url={url} err={e}")

    return {
        "status": "ok",
        "threshold": threshold,
        "limit": limit,
        "candidates": len(candidates),
        "updated": updated,
        "rerouted_non_pdf": rerouted,
        "failed": failed,
        "redownload": bool(redownload),
    }

def reextract_xlsx(threshold: int, limit: int, redownload: bool) -> Dict:
    candidates = get_low_xlsx_candidates(threshold=threshold, limit=limit)
    updated = 0
    failed = 0

    for doc_id, url in candidates:
        try:
            ok, _, reason, kind = ingest_xlsx(url, title_hint=None, force_redownload=redownload)
            if ok and kind == "xlsx":
                updated += 1
            else:
                failed += 1
                logger.error(f"REEXTRACT XLSX FAIL: doc_id={doc_id} url={url} err={reason} kind={kind}")
        except Exception as e:
            failed += 1
            logger.error(f"REEXTRACT XLSX EXCEPTION: doc_id={doc_id} url={url} err={e}")

    return {
        "status": "ok",
        "threshold": threshold,
        "limit": limit,
        "candidates": len(candidates),
        "updated": updated,
        "failed": failed,
        "redownload": bool(redownload),
    }


def repair_mislabeled(limit: int, redownload: bool) -> Dict:
    """
    Scans cmf_docs where file_type='pdf' and fixes those whose local file begins with PK...
    """
    rows = get_pdf_docs(limit=limit)
    scanned = 0
    fixed = 0
    missing = 0

    for _id, url, title, local_path in rows:
        scanned += 1
        if not local_path or not os.path.exists(local_path):
            missing += 1
            continue
        try:
            with open(local_path, "rb") as f:
                sig = f.read(8)
        except Exception:
            continue

        if sig.startswith(b"PK\x03\x04"):
            ok, _, _, kind = ingest_file(url, title_hint=title, force_redownload=redownload)
            if ok and kind == "xlsx":
                fixed += 1

    return {"status": "ok", "scanned": scanned, "fixed_to_xlsx": fixed, "missing_files": missing, "redownload": bool(redownload)}


# ----------------------------
# CLI
# ----------------------------
def main():
    ensure_schema()

    parser = argparse.ArgumentParser(description="CMF crawler + ingester (local).")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_crawl = sub.add_parser("crawl", help="Crawl seeds, ingest PDFs (and save HTML snapshots).")
    p_crawl.add_argument("--max-pages", type=int, default=60)
    p_crawl.add_argument("--max-docs", type=int, default=120, help="Max file ingests attempted per run from PDF links")
    p_crawl.add_argument("--sleep", type=float, default=0.2)
    p_crawl.add_argument("--seed", action="append", default=[], help="Override/add seeds (repeatable).")
    p_crawl.add_argument("--include-xlsx", action="store_true", help="Also ingest XLSX files found by link hints.")
    p_crawl.add_argument("--max-xlsx", type=int, default=200, help="Max XLSX docs per run (only if --include-xlsx).")

    p_re = sub.add_parser("reextract-low", help="Re-extract PDFs with low text length (auto-reroutes if not PDF).")
    p_re.add_argument("--threshold", type=int, default=300)
    p_re.add_argument("--limit", type=int, default=80)
    p_re.add_argument("--redownload", action="store_true")

    p_rx = sub.add_parser("reextract-xlsx", help="Re-extract XLSX with low text length.")
    p_rx.add_argument("--threshold", type=int, default=200)
    p_rx.add_argument("--limit", type=int, default=80)
    p_rx.add_argument("--redownload", action="store_true")

    p_fix = sub.add_parser("repair-mislabeled", help="Fix PDF rows whose stored file is actually PK/ZIP (XLSX).")
    p_fix.add_argument("--limit", type=int, default=500)
    p_fix.add_argument("--redownload", action="store_true")

    args = parser.parse_args()

    if args.cmd == "crawl":
        seeds = args.seed if args.seed else DEFAULT_SEEDS
        result = crawl_and_ingest(
            seeds=seeds,
            max_pages=args.max_pages,
            max_docs=args.max_docs,
            include_xlsx=args.include_xlsx,
            max_xlsx=args.max_xlsx,
            sleep_s=args.sleep
        )
        print(json.dumps(result, ensure_ascii=False, indent=2))

    elif args.cmd == "reextract-low":
        result = reextract_low(threshold=args.threshold, limit=args.limit, redownload=args.redownload)
        print(json.dumps(result, ensure_ascii=False, indent=2))

    elif args.cmd == "reextract-xlsx":
        result = reextract_xlsx(threshold=args.threshold, limit=args.limit, redownload=args.redownload)
        print(json.dumps(result, ensure_ascii=False, indent=2))

    elif args.cmd == "repair-mislabeled":
        result = repair_mislabeled(limit=args.limit, redownload=args.redownload)
        print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
