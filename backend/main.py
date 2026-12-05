"""FastAPI Backend API for the Vehicle Analytics Dashboard.

Reads live and historical vehicle crossing events from PostgreSQL
and exposes JSON endpoints consumed by the React frontend.
"""

import os
from contextlib import contextmanager
from typing import Any, Dict, List

import psycopg2
from psycopg2.extras import RealDictCursor
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware

DB_HOST = os.getenv("DB_HOST", "localhost")
DB_PORT = int(os.getenv("DB_PORT", "5432"))
DB_NAME = os.getenv("DB_NAME", "vehicle_analytics")
DB_USER = os.getenv("DB_USER", "postgres")
DB_PASSWORD = os.getenv("DB_PASSWORD", "postgres")

app = FastAPI(title="Vehicle Analytics API", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@contextmanager
def get_db_cursor():
    """Open a short-lived PostgreSQL connection and RealDictCursor."""
    conn = None
    try:
        conn = psycopg2.connect(
            host=DB_HOST,
            port=DB_PORT,
            dbname=DB_NAME,
            user=DB_USER,
            password=DB_PASSWORD,
            connect_timeout=5,
        )
        conn.autocommit = True
        with conn.cursor(cursor_factory=RealDictCursor) as cur:
            yield cur
    except psycopg2.Error as exc:
        raise HTTPException(status_code=503, detail=f"Database unavailable: {exc}") from exc
    finally:
        if conn is not None:
            conn.close()


@app.get("/api/health")
def health_check() -> Dict[str, str]:
    with get_db_cursor() as cur:
        cur.execute("SELECT 1;")
    return {"status": "ok", "database": "connected"}


@app.get("/api/stats")
def get_stats() -> Dict[str, Any]:
    """Return total vehicle count, breakdown by color, and breakdown by direction."""
    with get_db_cursor() as cur:
        cur.execute("SELECT COUNT(*)::int AS total FROM vehicle_events;")
        total_row = cur.fetchone()
        total_count = total_row["total"] if total_row else 0

        cur.execute(
            """
            SELECT color, COUNT(*)::int AS count
            FROM vehicle_events
            GROUP BY color
            ORDER BY count DESC, color ASC;
            """
        )
        by_color: List[Dict[str, Any]] = [dict(row) for row in cur.fetchall()]

        cur.execute(
            """
            SELECT direction, COUNT(*)::int AS count
            FROM vehicle_events
            GROUP BY direction
            ORDER BY direction ASC;
            """
        )
        by_direction: List[Dict[str, Any]] = [dict(row) for row in cur.fetchall()]

    return {
        "total_count": total_count,
        "by_color": by_color,
        "by_direction": by_direction,
    }


@app.get("/api/events")
def get_recent_events(limit: int = Query(default=25, ge=1, le=200)) -> Dict[str, Any]:
    """Return the most recent vehicle crossing events."""
    with get_db_cursor() as cur:
        cur.execute(
            """
            SELECT id, vehicle_id, color, direction, confidence, timestamp
            FROM vehicle_events
            ORDER BY timestamp DESC, id DESC
            LIMIT %s;
            """,
            (limit,),
        )
        rows = []
        for row in cur.fetchall():
            item = dict(row)
            if item.get("timestamp") is not None:
                item["timestamp"] = item["timestamp"].isoformat()
            rows.append(item)

    return {"events": rows}


@app.delete("/api/events")
def clear_events() -> Dict[str, str]:
    """Optional helper endpoint to reset analytics data before a fresh demo."""
    with get_db_cursor() as cur:
        cur.execute("TRUNCATE TABLE vehicle_events RESTART IDENTITY;")
    return {"status": "cleared"}
