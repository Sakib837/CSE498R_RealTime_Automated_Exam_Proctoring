"""HTTP/WebSocket telemetry client for Phase E backend."""

from __future__ import annotations

import json
import queue
import threading
from typing import Optional
from urllib.parse import urlparse
from urllib.request import Request, urlopen

from baseline.telemetry.events import AlertEvent
from baseline.validation import validate_backend_url


class TelemetryRemoteClient:
    """Non-blocking alert forwarder to FastAPI backend."""

    def __init__(
        self,
        backend_url: str,
        api_key: Optional[str] = None,
        max_queue: int = 500,
    ) -> None:
        parsed = urlparse(validate_backend_url(backend_url))
        self._http_url = self._to_http_url(backend_url)
        self._ws_url = self._to_ws_url(backend_url)
        self.api_key = api_key
        self._queue: queue.Queue = queue.Queue(maxsize=max_queue)
        self._dropped = 0
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._worker, daemon=True)
        self._thread.start()

    @staticmethod
    def _to_http_url(url: str) -> str:
        parsed = urlparse(url)
        scheme = "https" if parsed.scheme in ("https", "wss") else "http"
        base = f"{scheme}://{parsed.netloc}"
        if parsed.path and "/ws" in parsed.path:
            return base + "/api/alerts"
        return base.rstrip("/") + "/api/alerts"

    @staticmethod
    def _to_ws_url(url: str) -> str:
        parsed = urlparse(url)
        if parsed.scheme in ("ws", "wss"):
            path = parsed.path if parsed.path else "/ws/alerts"
            return url if "/ws/" in path else f"{parsed.scheme}://{parsed.netloc}/ws/alerts"
        scheme = "wss" if parsed.scheme == "https" else "ws"
        return f"{scheme}://{parsed.netloc}/ws/alerts"

    def send(self, event: AlertEvent) -> None:
        try:
            self._queue.put_nowait(event.to_dict())
        except queue.Full:
            self._dropped += 1

    def close(self) -> None:
        self._stop.set()
        self._thread.join(timeout=6.0)

    def _worker(self) -> None:
        while not self._stop.is_set():
            try:
                payload = self._queue.get(timeout=1.0)
            except queue.Empty:
                continue
            if not self._post_http(payload):
                self._post_ws(payload)

    def _post_http(self, payload: dict) -> bool:
        try:
            body = json.dumps(payload, separators=(",", ":")).encode("utf-8")
            headers = {"Content-Type": "application/json"}
            if self.api_key:
                headers["X-API-Key"] = self.api_key
            req = Request(self._http_url, data=body, headers=headers, method="POST")
            with urlopen(req, timeout=5) as resp:
                return 200 <= resp.status < 300
        except Exception:
            return False

    def _post_ws(self, payload: dict) -> None:
        try:
            import websocket  # type: ignore

            headers = [f"X-API-Key: {self.api_key}"] if self.api_key else []
            ws = websocket.create_connection(self._ws_url, header=headers, timeout=5)
            ws.send(json.dumps(payload, separators=(",", ":")))
            ws.close()
        except Exception:
            pass
