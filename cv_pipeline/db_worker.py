"""Asynchronous PostgreSQL writer using a background queue & worker thread.

Keeps database network I/O completely separate from the real-time CV loop
so frame processing never stalls on database commits.
"""

import logging
import queue
import threading
import time
from datetime import datetime, timezone
from typing import Optional

import psycopg2

from config import DB_HOST, DB_NAME, DB_PASSWORD, DB_PORT, DB_USER

logger = logging.getLogger("db_worker")


class AsyncDBWorker:
    """Thread-safe queue consumer that persists vehicle crossing events to PostgreSQL."""

    def __init__(self, max_queue_size: int = 1000):
        self._queue: queue.Queue = queue.Queue(maxsize=max_queue_size)
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._conn = None

    def start(self) -> None:
        """Start the background database writer thread."""
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._run, name="AsyncDBWorker", daemon=True)
        self._thread.start()
        logger.info("AsyncDBWorker started.")

    def stop(self) -> None:
        """Signal the worker to flush pending items and shut down."""
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=3.0)
        self._close_connection()
        logger.info("AsyncDBWorker stopped.")

    def enqueue_event(
        self,
        vehicle_id: int,
        color: str,
        direction: str,
        confidence: float = 0.0,
    ) -> None:
        """Non-blocking insert into the async queue."""
        event = (
            int(vehicle_id),
            str(color),
            str(direction),
            float(confidence),
            datetime.now(timezone.utc),
        )
        try:
            self._queue.put_nowait(event)
        except queue.Full:
            logger.warning("Event queue full; dropping event for vehicle_id=%s", vehicle_id)

    def _connect(self) -> bool:
        """Establish PostgreSQL connection and ensure schema exists."""
        try:
            self._conn = psycopg2.connect(
                host=DB_HOST,
                port=DB_PORT,
                dbname=DB_NAME,
                user=DB_USER,
                password=DB_PASSWORD,
                connect_timeout=5,
            )
            self._conn.autocommit = True
            with self._conn.cursor() as cur:
                cur.execute(
                    """
                    CREATE TABLE IF NOT EXISTS vehicle_events (
                        id SERIAL PRIMARY KEY,
                        vehicle_id INTEGER NOT NULL,
                        color VARCHAR(50) NOT NULL,
                        direction VARCHAR(20) NOT NULL,
                        confidence REAL DEFAULT 0.0,
                        timestamp TIMESTAMPTZ NOT NULL DEFAULT NOW()
                    );
                    """
                )
            logger.info("Connected to PostgreSQL at %s:%s/%s", DB_HOST, DB_PORT, DB_NAME)
            return True
        except Exception as exc:
            logger.warning("PostgreSQL connection failed (%s); retrying in 3s...", exc)
            self._conn = None
            return False

    def _close_connection(self) -> None:
        if self._conn is not None:
            try:
                self._conn.close()
            except Exception:
                pass
            self._conn = None

    def _run(self) -> None:
        while not self._stop_event.is_set() or not self._queue.empty():
            if self._conn is None:
                if not self._connect():
                    time.sleep(3.0)
                    continue

            try:
                event = self._queue.get(timeout=0.5)
            except queue.Empty:
                continue

            try:
                with self._conn.cursor() as cur:
                    cur.execute(
                        """
                        INSERT INTO vehicle_events (vehicle_id, color, direction, confidence, timestamp)
                        VALUES (%s, %s, %s, %s, %s);
                        """,
                        event,
                    )
                logger.info(
                    "Saved crossing event -> vehicle_id=%s color=%s direction=%s",
                    event[0],
                    event[1],
                    event[2],
                )
            except Exception as exc:
                logger.error("Failed to insert event (%s); reconnecting...", exc)
                self._close_connection()
                # Re-queue once so the event isn't lost on transient DB restart
                try:
                    self._queue.put_nowait(event)
                except queue.Full:
                    pass
                time.sleep(1.0)
            finally:
                self._queue.task_done()
