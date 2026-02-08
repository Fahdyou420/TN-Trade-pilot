import os
from fastapi import FastAPI, HTTPException
import pg8000

# ============================================================
# ENV
# ============================================================
DB_HOST = os.getenv("DB_HOST", "market-postgres")
DB_PORT = int(os.getenv("DB_PORT", "5432"))
DB_NAME = os.getenv("DB_NAME", "market")
DB_USER = os.getenv("DB_USER", "market")
DB_PASS = os.getenv("DB_PASS", "market")

# ============================================================
# DB
# ============================================================
def db_conn():
    return pg8000.connect(
        host=DB_HOST,
        port=DB_PORT,
        database=DB_NAME,
        user=DB_USER,
        password=DB_PASS,
    )

def ensure_schema():
    with db_conn() as conn, conn.cursor() as cur:
        cur.execute("""
        CREATE TABLE IF NOT EXISTS signals_daily (
          isin TEXT NOT NULL,
          seance DATE NOT NULL,
          ret_1d DOUBLE PRECISION,
          ret_5d DOUBLE PRECISION,
          ret_20d DOUBLE PRECISION,
          vol_ratio_20d DOUBLE PRECISION,
          range_pct DOUBLE PRECISION,
          signal_flag TEXT,
          computed_at TIMESTAMPTZ NOT NULL DEFAULT now(),
          PRIMARY KEY (isin, seance)
        );
        """)
        conn.commit()

# ============================================================
# FastAPI
# ============================================================
app = FastAPI(title="Tunisian Market Advisor API", version="3.0.0")

# ============================================================
# SIGNALS (PURE SQL)
# ============================================================
@app.post("/signals/compute_daily")
def compute_signals():
    try:
        ensure_schema()
        with db_conn() as conn, conn.cursor() as cur:
            cur.execute("""
            WITH latest AS (
              SELECT MAX(seance) AS seance FROM bvmt_prices_daily
            ),
            base AS (
              SELECT
                isin,
                seance,
                close,
                high,
                low,
                volume,
                LAG(close, 1)  OVER w AS close_1d,
                LAG(close, 5)  OVER w AS close_5d,
                LAG(close, 20) OVER w AS close_20d,
                AVG(volume)    OVER w20 AS avg_vol_20d
              FROM bvmt_prices_daily
              WINDOW
                w AS (PARTITION BY isin ORDER BY seance),
                w20 AS (PARTITION BY isin ORDER BY seance ROWS BETWEEN 20 PRECEDING AND 1 PRECEDING)
            )
            INSERT INTO signals_daily (
              isin, seance, ret_1d, ret_5d, ret_20d,
              vol_ratio_20d, range_pct, signal_flag
            )
            SELECT
              b.isin,
              b.seance,
              (b.close / b.close_1d) - 1,
              (b.close / b.close_5d) - 1,
              (b.close / b.close_20d) - 1,
              b.volume / NULLIF(b.avg_vol_20d, 0),
              (b.high - b.low) / NULLIF(b.close, 0),
              CASE
                WHEN b.volume / NULLIF(b.avg_vol_20d, 0) > 2 THEN 'HIGH_VOLUME'
                WHEN (b.high - b.low) / NULLIF(b.close, 0) > 0.08 THEN 'HIGH_VOLATILITY'
                WHEN (b.close / b.close_5d) - 1 > 0.1 THEN 'MOMENTUM_UP'
                WHEN (b.close / b.close_5d) - 1 < -0.1 THEN 'MOMENTUM_DOWN'
                ELSE 'NORMAL'
              END
            FROM base b
            JOIN latest l ON b.seance = l.seance
            ON CONFLICT (isin, seance) DO UPDATE SET
              ret_1d=EXCLUDED.ret_1d,
              ret_5d=EXCLUDED.ret_5d,
              ret_20d=EXCLUDED.ret_20d,
              vol_ratio_20d=EXCLUDED.vol_ratio_20d,
              range_pct=EXCLUDED.range_pct,
              signal_flag=EXCLUDED.signal_flag,
              computed_at=now();
            """)
            cur.execute("SELECT COUNT(*) FROM signals_daily WHERE seance = (SELECT MAX(seance) FROM bvmt_prices_daily);")
            count = cur.fetchone()[0]
            conn.commit()

        return {"status": "ok", "signals_computed": count}

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

from fastapi import FastAPI
from llama_inference import run_llama_inference

app = FastAPI()

@app.post("/run_inference")
async def get_inference(prompt: str):
    result = run_llama_inference(prompt)
    return {"response": result}

