import os
import re
import json
import time
import zipfile
import logging
from datetime import datetime, date
from pathlib import Path
from typing import Optional, List, Dict, Any

import requests
import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from sqlalchemy import create_engine, text
from ollama import Ollama


# ============================================================
# CONFIG
# ============================================================
DB_HOST = os.getenv("DB_HOST", "market-postgres")
DB_PORT = int(os.getenv("DB_PORT", "5432"))
DB_NAME = os.getenv("DB_NAME", "market")
DB_USER = os.getenv("DB_USER", "market")
DB_PASS = os.getenv("DB_PASS", "market")

DATA_ROOT = Path(os.getenv("DATA_ROOT", "/data"))
LOG_DIR = Path(os.getenv("LOG_DIR", "/logs"))

RAW_DIR = DATA_ROOT / "raw" / "bvmt"
RAW_DIR.mkdir(parents=True, exist_ok=True)
LOG_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# LOGGING
# ============================================================
logger = logging.getLogger("bvmt_scraper")
logger.setLevel(logging.INFO)

fh = logging.FileHandler(LOG_DIR / "bvmt_scraper.log", encoding="utf-8")
fh.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] %(message)s"))
logger.addHandler(fh)
logger.addHandler(logging.StreamHandler())


# ============================================================
# DATABASE
# ============================================================
engine = create_engine(
    f"postgresql+psycopg2://{DB_USER}:{DB_PASS}@{DB_HOST}:{DB_PORT}/{DB_NAME}",
    pool_pre_ping=True,
)


def ensure_schema() -> None:
    with engine.begin() as conn:
        conn.execute(text("""
        CREATE TABLE IF NOT EXISTS bvmt_files (
          id BIGSERIAL PRIMARY KEY,
          kind TEXT NOT NULL,
          year INT NOT NULL,
          url TEXT NOT NULL,
          local_path TEXT NOT NULL,
          sha256 TEXT,
          extracted BOOLEAN NOT NULL DEFAULT false,
          meta JSONB NOT NULL DEFAULT '{}'::jsonb,
          downloaded_at TIMESTAMPTZ NOT NULL DEFAULT now(),
          UNIQUE(kind, year)
        );
        """))

        conn.execute(text("""
        CREATE TABLE IF NOT EXISTS bvmt_symbols (
          isin TEXT PRIMARY KEY,
          name TEXT
        );
        """))

        conn.execute(text("""
        CREATE TABLE IF NOT EXISTS bvmt_prices_daily (
          isin TEXT NOT NULL,
          seance DATE NOT NULL,
          open DOUBLE PRECISION,
          close DOUBLE PRECISION,
          low DOUBLE PRECISION,
          high DOUBLE PRECISION,
          volume BIGINT,
          trades BIGINT,
          value DOUBLE PRECISION,
          PRIMARY KEY (isin, seance)
        );
        """))


# ============================================================
# FastAPI app
# ============================================================
# Define the FastAPI app here:
app = FastAPI(title="BVMT Scraper", version="1.1.0")


# ============================================================
# AI Model Integration (Ollama/LLama)
# ============================================================
ollama = Ollama("http://localhost:11434")  # Pointing to your local Ollama service


def ai_predict(prices: list) -> str:
    """
    Use AI (LLama via Ollama) to make predictions or generate a recommendation
    based on historical price data.
    """
    data = {
        "input": {
            "prices": prices,
        }
    }

    try:
        response = ollama.chat(model="myllama3", messages=[{"role": "user", "content": json.dumps(data)}])
        prediction = response.get("text", "")
    except Exception as e:
        logger.error(f"AI inference failed: {e}")
        raise HTTPException(500, "AI inference failed")
    
    if "buy" in prediction.lower():
        return "Buy Signal"
    elif "sell" in prediction.lower():
        return "Sell Signal"
    else:
        return "Hold"


# ============================================================
# Signal Generation
# ============================================================
def normalize_spaces(s: str) -> str:
    return re.sub(r"\s+", " ", str(s)).strip()


def parse_float(x: Any) -> Optional[float]:
    s = str(x).strip().replace(" ", "").replace(",", ".")
    if s in ("", "nan", "None"):
        return None
    try:
        return float(s)
    except Exception:
        return None


def parse_int(x: Any) -> Optional[int]:
    s = str(x).strip().replace(" ", "")
    if s in ("", "nan", "None"):
        return None
    try:
        return int(float(s))
    except Exception:
        return None


def parse_date_ddmmyyyy(x: Any) -> Optional[date]:
    try:
        return datetime.strptime(normalize_spaces(x), "%d/%m/%Y").date()
    except Exception:
        return None


def detect_bvmt_zip_url(year: int) -> str:
    return (
        "https://www.bvmt.com.tn/sites/default/files/"
        f"historiques/cotations/histo_cotation_{year}.zip"
    )


def download_stream(url: str, dest: Path, year: int) -> None:
    logger.info(f"Downloading {url}")
    try:
        with requests.get(url, stream=True, timeout=600) as r:
            r.raise_for_status()
            with dest.open("wb") as f:
                for chunk in r.iter_content(chunk_size=1024 * 1024):
                    if chunk:
                        f.write(chunk)
    except requests.exceptions.HTTPError as e:
        if e.response.status_code == 404:
            logger.error(f"File not found: {url}")
            raise HTTPException(404, f"BVMT data for {year} not available")
        else:
            logger.exception(f"HTTP error occurred: {e}")
            raise HTTPException(500, f"Failed to download data: {e}")
    except Exception as e:
        logger.exception(f"Download failed: {e}")
        raise HTTPException(500, f"Failed to download data: {e}")


def download_year(year: int = Query(..., ge=1990, le=2100)):
    ensure_schema()

    url = detect_bvmt_zip_url(year)
    year_dir = RAW_DIR / "cotation" / str(year)
    year_dir.mkdir(parents=True, exist_ok=True)

    zip_path = year_dir / Path(url).name
    try:
        download_stream(url, zip_path, year)
    except HTTPException as e:
        raise e

    extracted = extract_zip(zip_path, year_dir / "extracted")

    return {
        "status": "ok",
        "year": year,
        "zip": zip_path.name,
        "files_extracted": len(extracted),
    }


@app.post("/bvmt/ingest_year")
def ingest_year(year: int = Query(..., ge=1990, le=2100)):
    ensure_schema()

    extracted_dir = RAW_DIR / "cotation" / str(year) / "extracted"
    if not extracted_dir.exists():
        raise HTTPException(404, "Extracted folder not found")

    csv_files = list(extracted_dir.glob("*.csv"))
    if not csv_files:
        raise HTTPException(404, "No CSV found")

    df = pd.read_csv(csv_files[0], sep=";", dtype=str, engine="python")
    df.columns = [normalize_spaces(c) for c in df.columns]

    required = [
        "SEANCE", "CODE", "VALEUR", "OUVERTURE", "CLOTURE",
        "PLUS_BAS", "PLUS_HAUT", "QUANTITE_NEGOCIEE",
        "NB_TRANSACTION", "CAPITAUX"
    ]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise HTTPException(500, f"Missing columns: {missing}")

    symbols, prices = {}, []

    for _, r in df.iterrows():
        isin = normalize_spaces(r["CODE"])
        d = parse_date_ddmmyyyy(r["SEANCE"])
        if not isin or not d:
            continue

        symbols[isin] = normalize_spaces(r["VALEUR"])
        prices.append({
            "isin": isin,
            "seance": d,
            "open": parse_float(r["OUVERTURE"]),
            "close": parse_float(r["CLOTURE"]),
            "low": parse_float(r["PLUS_BAS"]),
            "high": parse_float(r["PLUS_HAUT"]),
            "volume": parse_int(r["QUANTITE_NEGOCIEE"]),
            "trades": parse_int(r["NB_TRANSACTION"]),
            "value": parse_float(r["CAPITAUX"]),
        })

    with engine.begin() as conn:
        for isin, name in symbols.items():
            conn.execute(text("""
                INSERT INTO bvmt_symbols(isin, name)
                VALUES (:isin, :name)
                ON CONFLICT (isin) DO UPDATE SET name=EXCLUDED.name
            """), {"isin": isin, "name": name})

        conn.execute(text("""
            INSERT INTO bvmt_prices_daily(
              isin, seance, open, close, low, high, volume, trades, value
            )
            VALUES (
              :isin, :seance, :open, :close, :low, :high, :volume, :trades, :value
            )
            ON CONFLICT (isin, seance) DO UPDATE SET
              open=EXCLUDED.open,
              close=EXCLUDED.close,
              low=EXCLUDED.low,
              high=EXCLUDED.high,
              volume=EXCLUDED.volume,
              trades=EXCLUDED.trades,
              value=EXCLUDED.value
        """), prices)

    return {"status": "ok", "year": year, "rows": len(prices)}


@app.post("/bvmt/run_daily")
def run_daily():
    """
    Daily job:
    - downloads current year ZIP
    - ingests it (idempotent)
    - returns a short daily summary
    """
    year = datetime.utcnow().year
    download_year(year)
    result = ingest_year(year)

    with engine.begin() as conn:
        latest = conn.execute(text("""
            SELECT seance, COUNT(*) AS rows
            FROM bvmt_prices_daily
            GROUP BY seance
            ORDER BY seance DESC
            LIMIT 1
        """)).mappings().first()

    return {
        "status": "ok",
        "year": year,
        "latest_seance": str(latest["seance"]) if latest else None,
        "rows_latest_day": int(latest["rows"]) if latest else 0,
    }
