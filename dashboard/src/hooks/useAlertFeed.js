import { useCallback, useEffect, useRef, useState } from "react";
import { fetchAlerts, mergeAlerts, wsUrl } from "../lib/api";

export function useAlertFeed() {
  const [alerts, setAlerts] = useState([]);
  const [connection, setConnection] = useState("connecting");
  const [error, setError] = useState(null);
  const [loading, setLoading] = useState(true);
  const wsRef = useRef(null);
  const reconnectRef = useRef(null);
  const reconnectAttempt = useRef(0);

  const fetchHistory = useCallback(async () => {
    try {
      const data = await fetchAlerts(50);
      setAlerts((prev) => mergeAlerts(prev, data.reverse()));
      setError(null);
    } catch (e) {
      setError(e.message);
    } finally {
      setLoading(false);
    }
  }, []);

  const connectWs = useCallback(() => {
    if (wsRef.current) wsRef.current.close();
    setConnection("connecting");

    try {
      const ws = new WebSocket(wsUrl());
      wsRef.current = ws;

      ws.onopen = () => {
        setConnection("live");
        reconnectAttempt.current = 0;
        if (reconnectRef.current) {
          clearTimeout(reconnectRef.current);
          reconnectRef.current = null;
        }
      };

      ws.onclose = (evt) => {
        if (evt.code === 1008) {
          setConnection("auth_error");
          setError("Live feed authentication failed. Check VITE_READ_TOKEN.");
          return;
        }
        setConnection("offline");
        const delay = Math.min(3000 * 2 ** reconnectAttempt.current, 30000);
        reconnectAttempt.current += 1;
        reconnectRef.current = setTimeout(connectWs, delay);
      };

      ws.onerror = () => setConnection("offline");

      ws.onmessage = (evt) => {
        try {
          const msg = JSON.parse(evt.data);
          setAlerts((prev) => mergeAlerts(prev, [msg]));
        } catch {
          /* ignore malformed payloads */
        }
      };
    } catch (e) {
      setConnection("offline");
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

  return { alerts, setAlerts, connection, error, setError, loading, refresh: fetchHistory };
}
