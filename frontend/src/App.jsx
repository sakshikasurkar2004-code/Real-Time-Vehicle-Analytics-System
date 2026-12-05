import { useEffect, useState } from "react";

const API_BASE = import.meta.env.VITE_API_BASE || "http://localhost:8000";
const STREAM_URL = import.meta.env.VITE_STREAM_URL || "http://localhost:8001/video_feed";

const COLOR_HEX = {
  white: "#f8fafc",
  black: "#1e293b",
  silver: "#cbd5e1",
  grey: "#64748b",
  red: "#ef4444",
  blue: "#3b82f6",
  green: "#22c55e",
  yellow: "#eab308",
  orange: "#f97316",
  brown: "#92400e",
  unknown: "#9ca3af",
};

function App() {
  const [stats, setStats] = useState({
    total_count: 0,
    by_color: [],
    by_direction: [],
  });
  const [events, setEvents] = useState([]);
  const [connected, setConnected] = useState(false);
  const [streamError, setStreamError] = useState(false);

  const fetchDashboardData = async () => {
    try {
      const [statsRes, eventsRes] = await Promise.all([
        fetch(`${API_BASE}/api/stats`),
        fetch(`${API_BASE}/api/events?limit=25`),
      ]);
      if (!statsRes.ok || !eventsRes.ok) {
        throw new Error("API error");
      }
      const statsData = await statsRes.json();
      const eventsData = await eventsRes.json();
      setStats(statsData);
      setEvents(eventsData.events || []);
      setConnected(true);
    } catch {
      setConnected(false);
    }
  };

  useEffect(() => {
    fetchDashboardData();
    const timer = setInterval(fetchDashboardData, 1500);
    return () => clearInterval(timer);
  }, []);

  const handleReset = async () => {
    try {
      await fetch(`${API_BASE}/api/events`, { method: "DELETE" });
      fetchDashboardData();
    } catch {
      // ignore
    }
  };

  const inboundCount =
    stats.by_direction.find((d) => d.direction === "inbound")?.count || 0;
  const outboundCount =
    stats.by_direction.find((d) => d.direction === "outbound")?.count || 0;
  const topColor =
    stats.by_color.length > 0 ? stats.by_color[0].color : "—";

  return (
    <div className="container">
      <header className="header">
        <div>
          <h1>Real-Time Vehicle Analytics Dashboard</h1>
          <p className="subtitle">
            MediaMTX RTSP → CPU CV Pipeline (YOLOv8 + SORT + Color Classifier) → PostgreSQL
          </p>
        </div>
        <div className="header-actions">
          <span className={`status-pill ${connected ? "" : "error"}`}>
            <span className="dot" />
            {connected ? "Live Connected" : "API Disconnected"}
          </span>
          <button className="btn-reset" onClick={handleReset}>
            Clear Data
          </button>
        </div>
      </header>

      {/* Live Metrics Panel */}
      <section className="metrics-grid">
        <div className="card">
          <div className="metric-label">Total Vehicles Counted</div>
          <div className="metric-value">{stats.total_count}</div>
        </div>
        <div className="card">
          <div className="metric-label">Inbound Crossings</div>
          <div className="metric-value" style={{ color: "#22c55e" }}>
            {inboundCount}
          </div>
        </div>
        <div className="card">
          <div className="metric-label">Outbound Crossings</div>
          <div className="metric-value" style={{ color: "#38bdf8" }}>
            {outboundCount}
          </div>
        </div>
        <div className="card">
          <div className="metric-label">Most Common Color</div>
          <div
            className="metric-value"
            style={{ textTransform: "capitalize", fontSize: "1.65rem" }}
          >
            {topColor}
          </div>
        </div>
      </section>

      {/* Live Annotated Stream + Color Breakdown */}
      <section className="main-grid">
        <div className="card">
          <div className="panel-title">
            <span>Live Annotated Stream (Bounding Boxes & Line)</span>
          </div>
          <div className="video-box">
            {!streamError ? (
              <img
                src={STREAM_URL}
                alt="Live Vehicle Detection Stream"
                onError={() => setStreamError(true)}
              />
            ) : (
              <div className="video-placeholder">
                <p>Waiting for CV Pipeline stream at {STREAM_URL}</p>
                <button
                  className="btn-reset"
                  style={{ marginTop: "10px" }}
                  onClick={() => setStreamError(false)}
                >
                  Retry Stream
                </button>
              </div>
            )}
          </div>
        </div>

        <div className="card">
          <div className="panel-title">
            <span>Breakdown by Vehicle Color</span>
            <span style={{ color: "var(--muted)", fontSize: "0.85rem" }}>
              {stats.by_color.length} colors
            </span>
          </div>
          {stats.by_color.length === 0 ? (
            <p className="empty-msg">
              No vehicles have crossed the counting line yet.
            </p>
          ) : (
            <div className="color-list">
              {stats.by_color.map((item) => {
                const pct =
                  stats.total_count > 0
                    ? Math.round((item.count / stats.total_count) * 100)
                    : 0;
                const hex = COLOR_HEX[item.color] || COLOR_HEX.unknown;
                return (
                  <div className="color-row" key={item.color}>
                    <div className="color-row-header">
                      <span className="color-name-wrap">
                        <span
                          className="swatch"
                          style={{ backgroundColor: hex }}
                        />
                        {item.color}
                      </span>
                      <span>
                        <strong>{item.count}</strong> ({pct}%)
                      </span>
                    </div>
                    <div className="bar-track">
                      <div
                        className="bar-fill"
                        style={{
                          width: `${pct}%`,
                          backgroundColor: hex,
                        }}
                      />
                    </div>
                  </div>
                );
              })}
            </div>
          )}
        </div>
      </section>

      {/* Live Data Table */}
      <section className="card">
        <div className="panel-title">
          <span>Recent Crossing Events (PostgreSQL)</span>
          <span style={{ color: "var(--muted)", fontSize: "0.85rem" }}>
            Auto-refreshing every 1.5s
          </span>
        </div>
        {events.length === 0 ? (
          <p className="empty-msg">No detection events recorded yet.</p>
        ) : (
          <div className="table-wrapper">
            <table>
              <thead>
                <tr>
                  <th>Event ID</th>
                  <th>Vehicle ID</th>
                  <th>Color</th>
                  <th>Direction</th>
                  <th>Confidence</th>
                  <th>Timestamp</th>
                </tr>
              </thead>
              <tbody>
                {events.map((ev) => {
                  const hex = COLOR_HEX[ev.color] || COLOR_HEX.unknown;
                  return (
                    <tr key={ev.id}>
                      <td>#{ev.id}</td>
                      <td>Vehicle #{ev.vehicle_id}</td>
                      <td>
                        <span className="badge">
                          <span
                            className="swatch"
                            style={{ backgroundColor: hex }}
                          />
                          {ev.color}
                        </span>
                      </td>
                      <td>
                        <span className={`badge badge-${ev.direction}`}>
                          {ev.direction}
                        </span>
                      </td>
                      <td>{(ev.confidence * 100).toFixed(0)}%</td>
                      <td>{new Date(ev.timestamp).toLocaleString()}</td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        )}
      </section>
    </div>
  );
}

export default App;
