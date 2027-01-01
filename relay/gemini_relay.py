"""Standalone zero-hardcoded-secrets Gemini Interactions API relay for DraftSage."""

from __future__ import annotations

import hmac
import json
import os
import sqlite3
import threading
from datetime import datetime, timezone
from typing import Any

import httpx
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, Response

try:
    from zoneinfo import ZoneInfo

    _PT_TZ = ZoneInfo("America/Los_Angeles")
except Exception:
    _PT_TZ = timezone.utc

_ALLOWED_MODELS = frozenset(
    m.strip().lower()
    for m in os.getenv("ALLOWED_MODELS", "gemini-helium,gemini-3.5-flash-lite").split(",")
    if m.strip()
)
_DAILY_REQUEST_CAP = max(0, int(os.getenv("DAILY_REQUEST_CAP", "120") or 0))
_MONTHLY_USD_CAP = max(0.0, float(os.getenv("MONTHLY_USD_CAP", "9.0") or 0.0))
_UPSTREAM_BASE_URL = os.getenv("UPSTREAM_BASE_URL", "https://generativelanguage.googleapis.com").strip().rstrip("/")
_UPSTREAM_PATH_OVERRIDE = os.getenv("UPSTREAM_PATH", "").strip()
_DB_PATH = os.getenv("RELAY_DB_PATH", "/tmp/relay_usage.db").strip() or "/tmp/relay_usage.db"

_lock = threading.RLock()
_mem_usage: dict[str, tuple[int, float]] = {}
_conn: sqlite3.Connection | None = None


def _day_month_keys() -> tuple[str, str]:
    now = datetime.now(tz=_PT_TZ)
    return now.strftime("%Y-%m-%d"), now.strftime("%Y-%m")


def _estimate_usd(model: str, in_tok: int, out_tok: int, think_tok: int) -> float:
    low = (model or "").strip().lower()
    if "flash-lite" in low:
        in_rate, out_rate = 0.30, 2.50
    elif "gemini-4-neon" in low or "gemini-4-carbon" in low:
        in_rate, out_rate = 2.50, 15.00
    else:
        in_rate, out_rate = 1.50, 7.50
    return round((max(0, in_tok) * in_rate + max(0, out_tok + think_tok) * out_rate) / 1_000_000.0, 6)


def _get_conn() -> sqlite3.Connection | None:
    global _conn
    if _conn is not None:
        return _conn
    try:
        conn = sqlite3.connect(_DB_PATH, timeout=5.0, check_same_thread=False)
        conn.execute(
            "CREATE TABLE IF NOT EXISTS usage_daily "
            "(day_key TEXT PRIMARY KEY, requests INTEGER NOT NULL, estimated_usd REAL NOT NULL)"
        )
        conn.commit()
        _conn = conn
    except sqlite3.Error:
        return None
    return _conn


def _usage_totals() -> tuple[str, int, float]:
    day_key, month_key = _day_month_keys()
    with _lock:
        conn = _get_conn()
        if conn is not None:
            try:
                d_row = conn.execute(
                    "SELECT COALESCE(requests, 0) FROM usage_daily WHERE day_key = ?",
                    (day_key,),
                ).fetchone()
                m_row = conn.execute(
                    "SELECT COALESCE(SUM(estimated_usd), 0.0) FROM usage_daily WHERE day_key LIKE ?",
                    (f"{month_key}-%",),
                ).fetchone()
                return day_key, int(d_row[0] if d_row else 0), round(float(m_row[0] if m_row else 0.0), 6)
            except sqlite3.Error:
                pass
        d_req = _mem_usage.get(day_key, (0, 0.0))[0]
        m_usd = sum(v[1] for k, v in _mem_usage.items() if k.startswith(f"{month_key}-"))
        return day_key, d_req, round(m_usd, 6)


def _reserve_request() -> tuple[bool, str, str]:
    with _lock:
        day_key, d_req, m_usd = _usage_totals()
        if _DAILY_REQUEST_CAP > 0 and d_req >= _DAILY_REQUEST_CAP:
            return False, day_key, f"Relay daily request cap reached ({d_req}/{_DAILY_REQUEST_CAP} per day)."
        if _MONTHLY_USD_CAP > 0 and m_usd >= _MONTHLY_USD_CAP:
            return False, day_key, f"Relay monthly USD cap reached (${m_usd:.2f}/${_MONTHLY_USD_CAP:.2f} monthly)."
        _add_usage(day_key, req_delta=1, usd_delta=0.0)
        return True, day_key, ""


def _add_usage(day_key: str, req_delta: int, usd_delta: float) -> None:
    with _lock:
        conn = _get_conn()
        if conn is not None:
            try:
                conn.execute(
                    "INSERT INTO usage_daily (day_key, requests, estimated_usd) VALUES (?, ?, ?) "
                    "ON CONFLICT(day_key) DO UPDATE SET "
                    "requests = MAX(0, requests + excluded.requests), "
                    "estimated_usd = MAX(0.0, estimated_usd + excluded.estimated_usd)",
                    (day_key, req_delta, usd_delta),
                )
                conn.commit()
                return
            except sqlite3.Error:
                pass
        cur_req, cur_usd = _mem_usage.get(day_key, (0, 0.0))
        _mem_usage[day_key] = (max(0, cur_req + req_delta), max(0.0, cur_usd + usd_delta))


def _is_authorized(request: Request) -> bool:
    expected = os.getenv("FRIEND_PASSCODE", "").strip()
    if not expected:
        return False
    supplied = request.headers.get("X-DraftSage-Passcode", "").strip()
    if not supplied:
        auth = request.headers.get("Authorization", "").strip()
        if auth.lower().startswith("bearer "):
            supplied = auth[7:].strip()
    return bool(supplied) and hmac.compare_digest(supplied, expected)


app = FastAPI(title="DraftSage Gemini Relay", docs_url=None, redoc_url=None)


@app.get("/health")
async def health() -> dict[str, Any]:
    day_key, d_req, m_usd = _usage_totals()
    return {
        "status": "ok",
        "day_key": day_key,
        "daily_requests": d_req,
        "daily_request_cap": _DAILY_REQUEST_CAP,
        "monthly_usd": m_usd,
        "monthly_usd_cap": _MONTHLY_USD_CAP,
        "allowed_models": sorted(_ALLOWED_MODELS),
    }


async def _proxy_interactions(request: Request, incoming_path: str) -> Response:
    if not _is_authorized(request):
        return JSONResponse(status_code=401, content={"error": {"status": "UNAUTHENTICATED", "message": "Invalid or missing passcode."}})
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key:
        return JSONResponse(status_code=503, content={"error": {"status": "UNAVAILABLE", "message": "Relay GEMINI_API_KEY is not set."}})
    try:
        body = await request.json()
    except Exception:
        return JSONResponse(status_code=400, content={"error": {"status": "INVALID_ARGUMENT", "message": "Invalid JSON body."}})
    if not isinstance(body, dict):
        return JSONResponse(status_code=400, content={"error": {"status": "INVALID_ARGUMENT", "message": "Request body must be a JSON object."}})

    model = str(body.get("model") or "").strip().lower()
    if not model or model not in _ALLOWED_MODELS:
        return JSONResponse(status_code=403, content={"error": {"status": "PERMISSION_DENIED", "message": f"Model '{model or 'unknown'}' is not allowed."}})

    ok, day_key, cap_msg = _reserve_request()
    if not ok:
        return JSONResponse(status_code=429, content={"error": {"status": "RESOURCE_EXHAUSTED", "message": cap_msg}})

    target_path = _UPSTREAM_PATH_OVERRIDE or incoming_path
    if not target_path.startswith("/"):
        target_path = f"/{target_path}"
    target_url = f"{_UPSTREAM_BASE_URL}{target_path}"

    try:
        async with httpx.AsyncClient(timeout=30.0) as client:
            upstream = await client.post(
                target_url,
                headers={"Content-Type": "application/json", "x-goog-api-key": api_key},
                json=body,
            )
    except Exception as exc:
        _add_usage(day_key, req_delta=-1, usd_delta=0.0)
        return JSONResponse(status_code=502, content={"error": {"status": "UNAVAILABLE", "message": f"Upstream error: {exc}"}})

    if upstream.status_code >= 400:
        _add_usage(day_key, req_delta=-1, usd_delta=0.0)
    else:
        try:
            data = upstream.json()
            usage = data.get("usage") if isinstance(data, dict) else None
            if isinstance(usage, dict):
                in_tok = int(usage.get("total_input_tokens") or usage.get("input_tokens") or 0)
                out_tok = int(usage.get("total_output_tokens") or usage.get("output_tokens") or 0)
                think_tok = int(usage.get("total_thought_tokens") or usage.get("thinking_tokens") or 0)
                _add_usage(day_key, req_delta=0, usd_delta=_estimate_usd(model, in_tok, out_tok, think_tok))
        except (ValueError, TypeError, json.JSONDecodeError):
            pass

    media_type = upstream.headers.get("content-type", "application/json").split(";")[0]
    return Response(content=upstream.content, status_code=upstream.status_code, media_type=media_type)


@app.post("/v1/interactions")
async def interactions_v1(request: Request) -> Response:
    return await _proxy_interactions(request, "/v1/interactions")


@app.post("/v1beta/interactions")
async def interactions_v1beta(request: Request) -> Response:
    return await _proxy_interactions(request, "/v1beta/interactions")
