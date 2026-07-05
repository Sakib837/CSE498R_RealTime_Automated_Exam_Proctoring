"""FastAPI telemetry receiver with WebSocket, REST, export, and snapshots."""

from __future__ import annotations

import csv
import io
import json
import os
import secrets
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import List, Literal, Set

from fastapi import Depends, FastAPI, Header, HTTPException, Query, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import ValidationError
from sqlalchemy import text
from sqlalchemy.orm import Session

from backend.app.db import AlertRecord, SessionLocal, engine, get_db, init_db
from backend.app.schemas import AlertIn, AlertOut

API_KEY = os.getenv("PROCTOR_API_KEY", "")
REQUIRE_API_KEY = os.getenv("REQUIRE_API_KEY", "false").lower() in ("1", "true", "yes")
MAX_WS_CLIENTS = int(os.getenv("MAX_WS_CLIENTS", "50"))
MAX_WS_INGEST_CLIENTS = int(os.getenv("MAX_WS_INGEST_CLIENTS", "10"))
MAX_ALERTS_PER_MINUTE = int(os.getenv("MAX_ALERTS_PER_MINUTE", "600"))
MAX_GLOBAL_ALERTS_PER_MINUTE = int(os.getenv("MAX_GLOBAL_ALERTS_PER_MINUTE", "1200"))
MAX_WS_MESSAGE_BYTES = int(os.getenv("MAX_WS_MESSAGE_BYTES", "2048"))
SNAPSHOT_ROOT = Path(os.getenv("SNAPSHOT_ROOT", "baseline/snapshots")).resolve()

app = FastAPI(title="CSE498R Proctoring Backend", version="2.1.0")

_cors_origins = [
    o.strip() for o in os.getenv("CORS_ORIGINS", "http://localhost:5173,http://localhost:3000").split(",") if o.strip()
]
app.add_middleware(
    CORSMiddleware,
    allow_origins=_cors_origins,
    allow_credentials=True,
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)

_live_clients: Set[WebSocket] = set()
_ws_ingest_clients: Set[WebSocket] = set()
_rate_counter: dict[str, int] = {}
_rate_lock = threading.Lock()


def _keys_match(provided: str | None, expected: str) -> bool:
    if provided is None:
        return False
    return secrets.compare_digest(provided, expected)


def _check_api_key(x_api_key: str | None) -> None:
    if REQUIRE_API_KEY and not API_KEY:
        raise HTTPException(status_code=500, detail="REQUIRE_API_KEY set but PROCTOR_API_KEY is empty")
    if API_KEY and not _keys_match(x_api_key, API_KEY):
        raise HTTPException(status_code=401, detail="Invalid API key")


def _optional_read_auth(
    x_api_key: str | None = Header(default=None),
    token: str | None = Query(default=None),
) -> None:
    """When API key is configured, protect read endpoints (header or snapshot token query)."""
    if not API_KEY:
        return
    if _keys_match(x_api_key, API_KEY) or _keys_match(token, API_KEY):
        return
    raise HTTPException(status_code=401, detail="Invalid API key")


def _safe_snapshot_path(name: str) -> Path:
    if not name or ".." in name or "/" in name or "\\" in name:
        raise HTTPException(status_code=400, detail="Invalid snapshot name")
    candidate = (SNAPSHOT_ROOT / name).resolve()
    if SNAPSHOT_ROOT not in candidate.parents and candidate != SNAPSHOT_ROOT:
        raise HTTPException(status_code=403, detail="Snapshot path denied")
    if not candidate.is_file():
        raise HTTPException(status_code=404, detail="Snapshot not found")
    return candidate


def _rate_limit(camera_id: str) -> None:
    minute = datetime.now(timezone.utc).strftime("%Y%m%d%H%M")
    global_key = f"_global:{minute}"
    cam_key = f"{camera_id}:{minute}"
    with _rate_lock:
        global_count = _rate_counter.get(global_key, 0) + 1
        cam_count = _rate_counter.get(cam_key, 0) + 1
        _rate_counter[global_key] = global_count
        _rate_counter[cam_key] = cam_count
        if len(_rate_counter) > 240:
            stale = sorted(_rate_counter)[:-120]
            for k in stale:
                _rate_counter.pop(k, None)
    if global_count > MAX_GLOBAL_ALERTS_PER_MINUTE:
        raise HTTPException(status_code=429, detail="Global rate limit exceeded")
    if cam_count > MAX_ALERTS_PER_MINUTE:
        raise HTTPException(status_code=429, detail="Rate limit exceeded")


def _persist_alert(alert: AlertIn, db: Session) -> AlertRecord:
    record = AlertRecord(
        alert_type=alert.t,
        person_id=alert.p,
        confidence=alert.c,
        timestamp_sec=alert.ts,
        camera_id=alert.cam,
        window_sec=alert.w,
        details_json=json.dumps(alert.d, separators=(",", ":")),
    )
    db.add(record)
    db.commit()
    db.refresh(record)
    return record


def _csv_cell(value) -> str:
    s = str(value)
    if s and s[0] in ("=", "+", "-", "@", "\t", "\r"):
        return "'" + s
    return s


async def _broadcast(record: AlertRecord) -> None:
    out = _to_out(record)
    payload = out.model_dump()
    dead: Set[WebSocket] = set()
    for client in list(_live_clients):
        try:
            await client.send_json(payload)
        except Exception:
            dead.add(client)
    _live_clients.difference_update(dead)


def _to_out(record: AlertRecord) -> AlertOut:
    return AlertOut(
        id=record.id,
        alert_type=record.alert_type,
        person_id=record.person_id,
        confidence=record.confidence,
        timestamp_sec=record.timestamp_sec,
        camera_id=record.camera_id,
        window_sec=record.window_sec,
        details_json=record.details_json,
        created_at=record.created_at.isoformat(),
    )


@app.on_event("startup")
def startup() -> None:
    if REQUIRE_API_KEY and not API_KEY:
        raise RuntimeError("REQUIRE_API_KEY is set but PROCTOR_API_KEY is empty")
    init_db()
    SNAPSHOT_ROOT.mkdir(parents=True, exist_ok=True)


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.get("/health/detail")
def health_detail(db: Session = Depends(get_db), _: None = Depends(_optional_read_auth)) -> dict:
    db_ok = True
    try:
        db.execute(text("SELECT 1"))
    except Exception:
        db_ok = False
    return {
        "status": "ok" if db_ok else "degraded",
        "database": "ok" if db_ok else "error",
        "ws_clients": len(_live_clients),
        "snapshot_root": str(SNAPSHOT_ROOT),
    }


@app.post("/api/alerts", response_model=AlertOut)
async def create_alert(
    alert: AlertIn,
    db: Session = Depends(get_db),
    x_api_key: str | None = Header(default=None),
) -> AlertOut:
    _check_api_key(x_api_key)
    _rate_limit(alert.cam)
    record = _persist_alert(alert, db)
    await _broadcast(record)
    return _to_out(record)


@app.get("/api/alerts/stats")
def alert_stats(
    db: Session = Depends(get_db),
    _: None = Depends(_optional_read_auth),
) -> dict:
    rows = db.query(AlertRecord.alert_type, AlertRecord.id).all()
    by_type: dict[str, int] = {}
    for alert_type, _ in rows:
        by_type[alert_type] = by_type.get(alert_type, 0) + 1
    return {"total": len(rows), "by_type": by_type}


@app.get("/api/alerts", response_model=List[AlertOut])
def list_alerts(
    limit: int = Query(default=50, ge=1, le=500),
    camera_id: str | None = Query(default=None, max_length=64),
    alert_type: str | None = Query(default=None, max_length=32),
    db: Session = Depends(get_db),
    _: None = Depends(_optional_read_auth),
) -> List[AlertOut]:
    q = db.query(AlertRecord).order_by(AlertRecord.id.desc())
    if camera_id:
        q = q.filter(AlertRecord.camera_id == camera_id)
    if alert_type:
        q = q.filter(AlertRecord.alert_type == alert_type)
    return [_to_out(r) for r in q.limit(limit).all()]


@app.get("/api/alerts/export")
def export_alerts(
    format: Literal["json", "csv"] = Query(default="json"),
    limit: int = Query(default=500, ge=1, le=5000),
    camera_id: str | None = Query(default=None, max_length=64),
    db: Session = Depends(get_db),
    _: None = Depends(_optional_read_auth),
):
    q = db.query(AlertRecord).order_by(AlertRecord.id.desc())
    if camera_id:
        q = q.filter(AlertRecord.camera_id == camera_id)
    rows = [_to_out(r) for r in q.limit(limit).all()]

    if format == "csv":
        buf = io.StringIO()
        writer = csv.writer(buf)
        writer.writerow(
            [
                "id", "alert_type", "person_id", "confidence", "timestamp_sec",
                "camera_id", "window_sec", "details_json", "created_at",
            ]
        )
        for r in rows:
            writer.writerow(
                [
                    r.id,
                    _csv_cell(r.alert_type),
                    r.person_id,
                    r.confidence,
                    r.timestamp_sec,
                    _csv_cell(r.camera_id),
                    r.window_sec,
                    _csv_cell(r.details_json or ""),
                    _csv_cell(r.created_at),
                ]
            )
        return StreamingResponse(
            iter([buf.getvalue()]),
            media_type="text/csv",
            headers={"Content-Disposition": 'attachment; filename="alerts_export.csv"'},
        )

    return {"alerts": [r.model_dump() for r in rows], "count": len(rows)}


@app.get("/api/snapshots/{filename}")
def get_snapshot(
    filename: str,
    x_api_key: str | None = Header(default=None),
    token: str | None = Query(default=None),
) -> FileResponse:
    _optional_read_auth(x_api_key=x_api_key, token=token)
    path = _safe_snapshot_path(filename)
    return FileResponse(path, media_type="image/jpeg")


@app.websocket("/ws/live")
async def websocket_live(websocket: WebSocket) -> None:
    """Subscribe-only stream for React dashboard."""
    if API_KEY:
        key = websocket.headers.get("x-api-key") or websocket.query_params.get("token")
        if not _keys_match(key, API_KEY):
            await websocket.close(code=1008)
            return

    if len(_live_clients) >= MAX_WS_CLIENTS:
        await websocket.close(code=1013)
        return

    await websocket.accept()
    _live_clients.add(websocket)
    try:
        while True:
            raw = await websocket.receive_text()
            if len(raw.encode("utf-8")) > MAX_WS_MESSAGE_BYTES:
                await websocket.close(code=1009)
                return
    except WebSocketDisconnect:
        pass
    finally:
        _live_clients.discard(websocket)


@app.websocket("/ws/alerts")
async def websocket_ingest(websocket: WebSocket) -> None:
    """Pipeline ingest: receive compact JSON alerts over WebSocket."""
    if API_KEY:
        key = websocket.headers.get("x-api-key")
        if not _keys_match(key, API_KEY):
            await websocket.close(code=1008)
            return

    if len(_ws_ingest_clients) >= MAX_WS_INGEST_CLIENTS:
        await websocket.close(code=1013)
        return

    await websocket.accept()
    _ws_ingest_clients.add(websocket)
    try:
        while True:
            raw = await websocket.receive_text()
            if len(raw.encode("utf-8")) > MAX_WS_MESSAGE_BYTES:
                continue
            try:
                data = json.loads(raw)
                alert = AlertIn.model_validate(data)
            except (json.JSONDecodeError, ValidationError):
                continue

            record = None
            db = SessionLocal()
            try:
                _rate_limit(alert.cam)
                record = _persist_alert(alert, db)
            except HTTPException:
                continue
            except Exception:
                continue
            finally:
                db.close()

            if record is not None:
                await _broadcast(record)
    except WebSocketDisconnect:
        pass
    finally:
        _ws_ingest_clients.discard(websocket)
