import { useCallback, useEffect, useMemo, useState } from "react";
import { ALERT_LABELS, ALERT_TYPES } from "./constants/alerts";
import { useAlertFeed } from "./hooks/useAlertFeed";
import { exportAlerts, parseDetails, snapshotUrl } from "./lib/api";

const CONNECTION_LABEL = {
  live: "Live",
  connecting: "Connecting",
  offline: "Reconnecting",
  auth_error: "Auth error",
};

function formatTime(alert) {
  if (alert.created_at) {
    try {
      return new Intl.DateTimeFormat(undefined, {
        dateStyle: "short",
        timeStyle: "medium",
      }).format(new Date(alert.created_at));
    } catch {
      /* fall through */
    }
  }
  const ts = alert.timestamp_sec;
  return ts != null ? `t=${Number(ts).toFixed(1)}s` : "—";
}

function SnapshotImage({ details, className }) {
  const url = snapshotUrl(details);
  const [failed, setFailed] = useState(false);
  if (!url) return null;
  if (failed) return <p className="thumb-error">Snapshot unavailable</p>;
  return (
    <img
      className={className}
      src={url}
      alt="Alert snapshot"
      loading="lazy"
      onError={() => setFailed(true)}
    />
  );
}

function EventDetail({ alert, onClose }) {
  const details = parseDetails(alert.details_json);
  const conf = Number(alert.confidence);
  return (
    <>
      <h2 id="detail-title">Event detail</h2>
      <p className="detail-row"><strong>Type:</strong> {alert.alert_type}</p>
      <p className="detail-row">
        <strong>Confidence:</strong>{" "}
        {Number.isFinite(conf) ? `${(conf * 100).toFixed(1)}%` : "—"}
      </p>
      <p className="detail-row"><strong>Person:</strong> {alert.person_id}</p>
      <p className="detail-row"><strong>Camera:</strong> {alert.camera_id}</p>
      <p className="detail-row"><strong>Time:</strong> {formatTime(alert)}</p>
      <pre>{JSON.stringify(details, null, 2)}</pre>
      <SnapshotImage details={details} className="detail-snap" />
      <button type="button" className="btn-secondary" style={{ width: "100%", marginTop: "0.5rem" }} onClick={onClose}>
        Close
      </button>
    </>
  );
}

export default function App() {
  const { alerts, connection, error, setError, loading } = useAlertFeed();
  const [filter, setFilter] = useState("ALL");
  const [selected, setSelected] = useState(null);
  const [exporting, setExporting] = useState(null);
  const [theme, setTheme] = useState(() => localStorage.getItem("theme") || "dark");

  useEffect(() => {
    document.documentElement.setAttribute("data-theme", theme);
  }, [theme]);

  useEffect(() => {
    if (!selected) return;
    const onKey = (e) => e.key === "Escape" && setSelected(null);
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [selected]);

  const toggleTheme = () => {
    const next = theme === "dark" ? "light" : "dark";
    setTheme(next);
    localStorage.setItem("theme", next);
  };

  const handleExport = useCallback(async (format) => {
    setExporting(format);
    setError(null);
    try {
      const result = await exportAlerts(format);
      const blob =
        format === "csv"
          ? result
          : new Blob([JSON.stringify(result, null, 2)], { type: "application/json" });
      const url = URL.createObjectURL(blob);
      const a = document.createElement("a");
      a.href = url;
      a.download = `alerts_export.${format}`;
      a.click();
      URL.revokeObjectURL(url);
    } catch (e) {
      setError(e.message);
    } finally {
      setExporting(null);
    }
  }, [setError]);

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
    <div className="app-shell">
      <header className="app-header">
        <div className="brand">
          <h1>CSE498R Exam Proctoring</h1>
          <span className="subtitle">Real-time anomaly monitor</span>
        </div>
        <div className="header-actions">
          <span className={`status-pill ${connection}`} aria-live="polite">
            {CONNECTION_LABEL[connection] || connection}
          </span>
          <button type="button" className="icon-btn" onClick={toggleTheme} aria-label="Toggle theme">
            {theme === "dark" ? "☀" : "☾"}
          </button>
        </div>
      </header>

      {error && (
        <div className="banner-error" role="alert">
          {error}
        </div>
      )}

      {loading && (
        <div className="loading-bar" aria-hidden="true">
          <span />
        </div>
      )}

      <section className="toolbar" aria-label="Filters and export">
        <div className="chip-group" role="group" aria-label="Alert type filter">
          {ALERT_TYPES.map((t) => (
            <button
              key={t}
              type="button"
              className={`chip ${filter === t ? "active" : ""}`}
              aria-pressed={filter === t}
              onClick={() => setFilter(t)}
            >
              {ALERT_LABELS[t] || t}
            </button>
          ))}
        </div>
        <div className="chip-group">
          <button type="button" className="btn-secondary" disabled={!!exporting} onClick={() => handleExport("csv")}>
            {exporting === "csv" ? "Exporting…" : "Export CSV"}
          </button>
          <button type="button" className="btn-secondary" disabled={!!exporting} onClick={() => handleExport("json")}>
            {exporting === "json" ? "Exporting…" : "Export JSON"}
          </button>
        </div>
      </section>

      <section className="stats-grid" aria-label="Alert statistics">
        <div className="stat-card">
          <span className="label">Shown (buffer)</span>
          <span className="value">{alerts.length}</span>
        </div>
        {ALERT_TYPES.slice(1).map((t) => (
          <div key={t} className="stat-card" data-type={t}>
            <span className="label">{ALERT_LABELS[t]}</span>
            <span className="value">{stats[t] || 0}</span>
          </div>
        ))}
      </section>

      <div className={`layout-main ${selected ? "has-detail" : ""}`}>
        <ul className="alert-list" role="list" aria-label="Alert feed">
          {filtered.length === 0 && !loading && (
            <li className="alert-card empty">No alerts yet — start the pipeline to see events.</li>
          )}
          {[...filtered].reverse().map((a, i) => {
            const details = parseDetails(a.details_json);
            const conf = Number(a.confidence);
            const isSelected = selected?.id === a.id;
            return (
              <li key={a.id ?? `${a.timestamp_sec}-${a.alert_type}-${i}`}>
                <button
                  type="button"
                  className={`alert-card ${isSelected ? "selected" : ""}`}
                  data-alert-type={a.alert_type}
                  aria-current={isSelected ? "true" : undefined}
                  onClick={() => setSelected(a)}
                  style={{ width: "100%", textAlign: "left" }}
                >
                  <div className="alert-card-header">
                    <span className="alert-type-badge">{a.alert_type}</span>
                    <span className="confidence">
                      {Number.isFinite(conf) ? `${(conf * 100).toFixed(0)}%` : "—"}
                    </span>
                  </div>
                  <div className="alert-meta">
                    Person {a.person_id} · Cam {a.camera_id} · {formatTime(a)}
                  </div>
                  <SnapshotImage details={details} className="thumb" />
                </button>
              </li>
            );
          })}
        </ul>

        {selected && (
          <aside className="detail-panel desktop-only" aria-labelledby="detail-title">
            <EventDetail alert={selected} onClose={() => setSelected(null)} />
          </aside>
        )}
      </div>

      {selected && (
        <div
          className="detail-overlay"
          role="dialog"
          aria-modal="true"
          aria-labelledby="detail-title"
          onClick={() => setSelected(null)}
        >
          <div className="detail-panel" onClick={(e) => e.stopPropagation()}>
            <EventDetail alert={selected} onClose={() => setSelected(null)} />
          </div>
        </div>
      )}
    </div>
  );
}
