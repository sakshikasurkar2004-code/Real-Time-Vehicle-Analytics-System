-- Database schema for Real-Time Vehicle Analytics Pipeline
-- Matches the required schema: id, vehicle_id, color, timestamp, direction

CREATE TABLE IF NOT EXISTS vehicle_events (
    id SERIAL PRIMARY KEY,
    vehicle_id INTEGER NOT NULL,
    color VARCHAR(50) NOT NULL,
    direction VARCHAR(20) NOT NULL,
    confidence REAL DEFAULT 0.0,
    timestamp TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

-- Index for fast dashboard sorting and color aggregation
CREATE INDEX IF NOT EXISTS idx_vehicle_events_timestamp
    ON vehicle_events (timestamp DESC);

CREATE INDEX IF NOT EXISTS idx_vehicle_events_color
    ON vehicle_events (color);
