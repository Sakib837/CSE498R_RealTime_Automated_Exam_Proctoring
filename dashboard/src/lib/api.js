const API_BASE = import.meta.env.VITE_API_URL || "";
const READ_TOKEN =
  import.meta.env.VITE_READ_TOKEN ||
  import.meta.env.VITE_SNAPSHOT_TOKEN ||
  "";

function withToken(url) {
  if (!READ_TOKEN) return url;
  const sep = url.includes("?") ? "&" : "?";
  return `${url}${sep}token=${encodeURIComponent(READ_TOKEN)}`;
}

export function readTokenQuery() {
  return READ_TOKEN ? `?token=${encodeURIComponent(READ_TOKEN)}` : "";
}

export function authHeaders() {
  const h = {};
  const key = import.meta.env.VITE_API_KEY;
  if (key) h["X-API-Key"] = key;
  return h;
}

export function wsUrl() {
  const base =
    import.meta.env.VITE_WS_URL ||
    `${window.location.protocol === "https:" ? "wss" : "ws"}://${window.location.host}/ws/live`;
  const sep = base.includes("?") ? "&" : "?";
  return READ_TOKEN ? `${base}${sep}token=${encodeURIComponent(READ_TOKEN)}` : base;
}

export function parseDetails(detailsJson) {
  if (!detailsJson) return {};
  try {
    return typeof detailsJson === "string" ? JSON.parse(detailsJson) : detailsJson;
  } catch {
    return {};
  }
}

export function snapshotUrl(details) {
  const raw = details?.snapshot || details?.d?.snapshot;
  if (!raw) return null;
  const base = raw.split(/[/\\]/).pop();
  return `${API_BASE}/api/snapshots/${encodeURIComponent(base)}${readTokenQuery()}`;
}

export function mergeAlerts(prev, incoming) {
  const byId = new Map();
  const noId = [];

  for (const a of prev) {
    if (a.id != null) byId.set(a.id, a);
    else noId.push(a);
  }
  for (const a of incoming) {
    if (a.id != null) byId.set(a.id, a);
    else noId.push(a);
  }
  return [...byId.values(), ...noId].slice(-100);
}

export async function fetchAlerts(limit = 50, alertType = null) {
  const params = new URLSearchParams({ limit: String(limit) });
  if (alertType && alertType !== "ALL") params.set("alert_type", alertType);
  const res = await fetch(withToken(`${API_BASE}/api/alerts?${params}`), { headers: authHeaders() });
  if (!res.ok) throw new Error(`HTTP ${res.status}`);
  return res.json();
}

export async function exportAlerts(format, limit = 500) {
  const res = await fetch(
    withToken(`${API_BASE}/api/alerts/export?format=${format}&limit=${limit}`),
    { headers: authHeaders() },
  );
  if (!res.ok) throw new Error(`Export failed: HTTP ${res.status}`);
  return format === "csv" ? res.blob() : res.json();
}

export async function fetchHealth() {
  const res = await fetch(`${API_BASE}/health`);
  if (!res.ok) throw new Error(`Health check failed: HTTP ${res.status}`);
  return res.json();
}
