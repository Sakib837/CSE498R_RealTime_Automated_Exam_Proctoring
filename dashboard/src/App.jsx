import { useEffect, useState, useCallback, useMemo, useRef } from "react";

const API_BASE = import.meta.env.VITE_API_URL || "";
const SNAPSHOT_TOKEN = import.meta.env.VITE_SNAPSHOT_TOKEN || "";
const WS_BASE =
  import.meta.env.VITE_WS_URL ||
  `${window.location.protocol === "https:" ? "wss" : "ws"}://${window.location.host}/ws/live`;

const ALERT_COLORS = {
  HEAD_YAW: "#f59e0b",
  HAND_PROXIMITY: "#ef4444",
  OBJECT_DETECTED: "#8b5cf6",
  STGCN_CHEAT: "#dc2626",
};

const ALERT_TYPES = ["ALL", "HEAD_YAW", "HAND_PROXIMITY", "OBJECT_DETECTED", "STGCN_CHEAT"];

function authHeaders() {
  const h = {};
  const key = import.meta.env.VITE_API_KEY;
  if (key) h["X-API-Key"] = key;
  return h;
}

function parseDetails(detailsJson) {
  if (!detailsJson) return {};
  try {
    return typeof detailsJson === "string" ? JSON.parse(detailsJson) : detailsJson;
  } catch {
    return {};
  }
}

function snapshotUrl(details) {
  const raw = details?.snapshot || details?.d?.snapshot;
  if (!raw) return null;
  const base = raw.split(/[/\\]/).pop();
  const q = SNAPSHOT_TOKEN ? `?token=${encodeURIComponent(SNAPSHOT_TOKEN)}` : "";
  return `${API_BASE}/api/snapshots/${encodeURIComponent(base)}${q}`;
}

function mergeAlerts(prev, incoming) {
  const byId = new Map();
  for (const a of prev) {
    if (a.id != null) byId.set(a.id, a);
  }
  for (const a of incoming) {
    if (a.id != null) byId.set(a.id, a);
    else prev.push(a);
  }
  const merged = [...byId.values()];
  if (merged.length < prev.length + incoming.length) {
    for (const a of incoming) {
      if (a.id == null) merged.push(a);
    }
  }
  return merged.slice(-100);
}

export default function App() {
  const [alerts, setAlerts] = useState([]);
  const [connected, setConnected] = useState(false);
  const [error, setError] = useState(null);
  const [filter, setFilter] = useState("ALL");
  const [selected, setSelected] = useState(null);
  const wsRef = useRef(null);
  const reconnectRef = useRef(null);

  const fetchHistory = useCallback(async () => {
    try {
      const res = await fetch(`${API_BASE}/api/alerts?limit=50`, { headers: authHeaders() });
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const data = await res.json();
      setAlerts((prev) => mergeAlerts(prev, data.reverse()));
      setError(null);
    } catch (e) {
      setError(e.message);
    }
  }, []);

  const exportAlerts = useCallback(async (format) => {
    try {
      const res = await fetch(`${API_BASE}/api/alerts/export?format=${format}&limit=500`, {
        headers: authHeaders(),
      });
      if (!res.ok) throw new Error(`Export failed: HTTP ${res.status}`);
      const blob =
        format === "csv"
          ? await res.blob()
          : new Blob([JSON.stringify(await res.json(), null, 2)], { type: "application/json" });
      const url = URL.createObjectURL(blob);
      const a = document.createElement("a");
      a.href = url;
      a.download = `alerts_export.${format}`;
      a.click();
      URL.revokeObjectURL(url);
    } catch (e) {
      setError(e.message);
    }
  }, []);

  const connectWs = useCallback(() => {
    if (wsRef.current) {
      wsRef.current.close();
    }
    try {
      const ws = new WebSocket(WS_BASE);
      wsRef.current = ws;
      ws.onopen = () => {
        setConnected(true);
        if (reconnectRef.current) {
          clearTimeout(reconnectRef.current);
          reconnectRef.current = null;
        }
      };
      ws.onclose = () => {
        setConnected(false);
        reconnectRef.current = setTimeout(connectWs, 3000);
      };
      ws.onerror = () => setConnected(false);
      ws.onmessage = (evt) => {
        try {
          const msg = JSON.parse(evt.data);
          setAlerts((prev) => mergeAlerts(prev, [msg]));
        } catch {
          /* ignore malformed live payloads */
        }
      };
    } catch (e) {
      setError(e.message);
    }
  }, []);

  useEffect(() => {
    fetchHistory();
    connectWs();
    const interval = setInterval(fetchHistory, 10000);
    return () => {
      clearInterval(interval);
      if (reconnectRef.current) clearTimeout(reconnectRef.current);
      if (wsRef.current) wsRef.current.close();
    };
  }, [fetchHistory, connectWs]);

  const filtered = useMemo(
    () => (filter === "ALL" ? alerts : alerts.filter((a) => a.alert_type === filter)),
    [alerts, filter]
  );

  const stats = useMemo(() => {
    const byType = {};
    for (const t of ALERT_TYPES.slice(1)) byType[t] = 0;
    for (const a of alerts) byType[a.alert_type] = (byType[a.alert_type] || 0) + 1;
    return byType;
  }, [alerts]);

  return (
    <div className="app">
      <header>
        <h1>CSE498R Exam Proctoring</h1>
        <span className={`status ${connected ? "live" : "offline"}`}>
          {connected ? "Live" : "Reconnecting…"}
        </span>
      </header>
      {error && <p className="error">{error}</p>}

      <section className="toolbar">
        <div className="filters">
          {ALERT_TYPES.map((t) => (
            <button
              key={t}
              type="button"
              className={filter === t ? "active" : ""}
              onClick={() => setFilter(t)}
            >
              {t === "ALL" ? "All" : t.replace("_", " ")}
            </button>
          ))}
        </div>
        <div className="exports">
          <button type="button" onClick={() => exportAlerts("csv")}>Export CSV</button>
          <button type="button" onClick={() => exportAlerts("json")}>Export JSON</button>
        </div>
      </section>

      <section className="stats">
        <div className="stat">
          <span className="label">Total alerts</span>
          <span className="value">{alerts.length}</span>
        </div>
        <div className="stat">
          <span className="label">ST-GCN</span>
          <span className="value">{stats.STGCN_CHEAT || 0}</span>
        </div>
        <div className="stat">
          <span className="label">Rule alerts</span>
          <span className="value">
            {(stats.HEAD_YAW || 0) + (stats.HAND_PROXIMITY || 0) + (stats.OBJECT_DETECTED || 0)}
          </span>
        </div>
      </section>

      <div className="layout">
        <ul className="alert-list">
          {filtered.length === 0 && <li className="empty">No alerts yet</li>}
          {[...filtered].reverse().map((a, i) => {
            const details = parseDetails(a.details_json);
            const snap = snapshotUrl(details);
            return (
              <li
                key={a.id ?? `${a.timestamp_sec}-${a.alert_type}-${i}`}
                className={selected?.id === a.id ? "selected" : ""}
                style={{ borderLeftColor: ALERT_COLORS[a.alert_type] || "#64748b" }}
                onClick={() => setSelected(a)}
                onKeyDown={(e) => e.key === "Enter" && setSelected(a)}
                role="button"
                tabIndex={0}
              >
                <div className="alert-header">
                  <strong>{a.alert_type}</strong>
                  <span className="conf">{(a.confidence * 100).toFixed(0)}%</span>
                </div>
                <div className="meta">
                  Person {a.person_id} · Cam {a.camera_id} · t={a.timestamp_sec?.toFixed?.(1) ?? a.timestamp_sec}s
                </div>
                {snap && <img className="thumb" src={snap} alt="Alert snapshot" loading="lazy" />}
              </li>
            );
          })}
        </ul>

        {selected && (
          <aside className="detail-panel">
            <h2>Event detail</h2>
            <p><strong>Type:</strong> {selected.alert_type}</p>
            <p><strong>Confidence:</strong> {(selected.confidence * 100).toFixed(1)}%</p>
            <p><strong>Person:</strong> {selected.person_id}</p>
            <p><strong>Camera:</strong> {selected.camera_id}</p>
            <p><strong>Window:</strong> {selected.window_sec}s</p>
            <pre>{JSON.stringify(parseDetails(selected.details_json), null, 2)}</pre>
            {snapshotUrl(parseDetails(selected.details_json)) && (
              <img
                className="detail-snap"
                src={snapshotUrl(parseDetails(selected.details_json))}
                alt="Selected alert snapshot"
              />
            )}
            <button type="button" className="close-detail" onClick={() => setSelected(null)}>Close</button>
          </aside>
        )}
      </div>
    </div>
  );
}
