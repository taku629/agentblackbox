"""FastAPI dashboard for agentblackbox."""
from __future__ import annotations

import json
import html
import sqlite3
import time
from datetime import datetime, timedelta
from pathlib import Path
from typing import Optional

import hashlib
import hmac
import os
import secrets

from fastapi import FastAPI, Request, Query, HTTPException, Depends
from fastapi.responses import HTMLResponse, Response, JSONResponse
from fastapi.templating import Jinja2Templates

from agentblackbox.storage import DEFAULT_DB_PATH, SQLiteStorage

_TEMPLATES_DIR = Path(__file__).parent / "templates"


def _require_api_key(api_key: Optional[str] = None):
    """Returns a dependency that validates X-Api-Key header when cloud mode is active."""
    def _check(request: Request):
        if api_key is None:
            return  # local mode — no auth
        key = request.headers.get("X-Api-Key", "")
        if not hmac.compare_digest(key, api_key):
            raise HTTPException(status_code=401, detail="Invalid API key")
    return _check


def create_app(db_path: Optional[Path] = None, api_key: Optional[str] = None) -> FastAPI:
    db_path = Path(db_path) if db_path else DEFAULT_DB_PATH
    db = DBHelper(db_path)
    store = SQLiteStorage(db_path)
    auth = _require_api_key(api_key)

    templates = Jinja2Templates(directory=str(_TEMPLATES_DIR))
    templates.env.filters["pretty_json"] = _pretty_json
    templates.env.filters["fmt_cost"] = lambda v: f"${v:.6f}" if v else "$0.000000"
    templates.env.filters["fmt_ns"] = lambda ns: datetime.fromtimestamp(ns / 1e9).strftime("%Y-%m-%d %H:%M:%S") if ns else "—"

    app = FastAPI(title="AgentBlackBox Dashboard", docs_url=None, redoc_url=None)

    # ── Screen 1: Sessions list ──────────────────────────────────────────

    @app.get("/", response_class=HTMLResponse, dependencies=[Depends(auth)])
    async def sessions_page(
        request: Request,
        agent_name: str = "",
        status: str = "",
        date_from: str = "",
        date_to: str = "",
    ):
        filters = dict(agent_name=agent_name, status=status, date_from=date_from, date_to=date_to)
        return templates.TemplateResponse(request, "sessions.html", {
            "sessions": db.get_sessions(**filters),
            "stats": db.get_summary_stats(),
            "agents": db.get_distinct_agents(),
            "filters": filters,
        })

    @app.get("/api/sessions", response_class=HTMLResponse, dependencies=[Depends(auth)])
    async def api_sessions(
        request: Request,
        agent_name: str = "",
        status: str = "",
        date_from: str = "",
        date_to: str = "",
    ):
        filters = dict(agent_name=agent_name, status=status, date_from=date_from, date_to=date_to)
        return templates.TemplateResponse(request, "partials/sessions_rows.html", {
            "sessions": db.get_sessions(**filters),
        })

    # ── Screen 2: Session detail ─────────────────────────────────────────

    @app.get("/sessions/{session_id}", response_class=HTMLResponse, dependencies=[Depends(auth)])
    async def session_detail(request: Request, session_id: str):
        detail = db.get_session_detail(session_id)
        if not detail:
            return HTMLResponse(_not_found_html("Session not found"), status_code=404)
        return templates.TemplateResponse(request, "session_detail.html", detail)

    @app.get("/sessions/{session_id}/export", dependencies=[Depends(auth)])
    async def export_session(session_id: str):
        data = db.export_session_json(session_id)
        if data is None:
            return Response("Session not found", status_code=404)
        safe_id = "".join(ch for ch in session_id[:8] if ch.isalnum() or ch in "-_") or "export"
        return Response(
            content=json.dumps(data, ensure_ascii=False, indent=2, default=str),
            media_type="application/json",
            headers={"Content-Disposition": f'attachment; filename="session_{safe_id}.json"'},
        )

    # ── Screen 3: Analytics ──────────────────────────────────────────────

    @app.get("/analytics", response_class=HTMLResponse, dependencies=[Depends(auth)])
    async def analytics_page(request: Request, period: str = "7d"):
        if period not in ("24h", "7d", "30d"):
            period = "7d"
        analytics = db.get_analytics_data(period)
        return templates.TemplateResponse(request, "analytics.html", {
            "period": period,
            "analytics_json": _safe_script_json(analytics),
            "analytics": analytics,
        })

    # ── Cloud ingest API ─────────────────────────────────────────────────

    @app.post("/api/v1/ingest/session", dependencies=[Depends(auth)])
    async def ingest_session(request: Request):
        body = await request.json()
        from agentblackbox.models import Session
        s = Session(
            session_id=body["session_id"],
            agent_name=body["agent_name"],
            start_time=body["start_time"],
            status=body.get("status", "running"),
            metadata=body.get("metadata", {}),
        )
        try:
            store.create_session(s)
        except Exception:
            pass  # duplicate — ignore
        return JSONResponse({"ok": True})

    @app.post("/api/v1/ingest/session/update", dependencies=[Depends(auth)])
    async def ingest_session_update(request: Request):
        body = await request.json()
        from agentblackbox.models import Session
        existing = store.get_session(body["session_id"])
        if existing:
            existing.end_time = body.get("end_time")
            existing.status = body.get("status", existing.status)
            existing.total_cost_usd = body.get("total_cost_usd", existing.total_cost_usd)
            store.update_session(existing)
        return JSONResponse({"ok": True})

    @app.post("/api/v1/ingest/llm_call", dependencies=[Depends(auth)])
    async def ingest_llm_call(request: Request):
        body = await request.json()
        from agentblackbox.models import LLMCall
        call = LLMCall(
            id=body["id"],
            session_id=body["session_id"],
            timestamp=body["timestamp"],
            model=body["model"],
            input_tokens=body["input_tokens"],
            output_tokens=body["output_tokens"],
            input_text=body.get("input_text", ""),
            output_text=body.get("output_text", ""),
            duration_ms=body.get("duration_ms", 0.0),
            cost_usd=body.get("cost_usd", 0.0),
        )
        store.insert_llm_call(call)
        return JSONResponse({"ok": True})

    @app.post("/api/v1/ingest/tool_call", dependencies=[Depends(auth)])
    async def ingest_tool_call(request: Request):
        body = await request.json()
        from agentblackbox.models import ToolCall
        call = ToolCall(
            id=body["id"],
            session_id=body["session_id"],
            timestamp=body["timestamp"],
            tool_name=body["tool_name"],
            arguments=body.get("arguments", {}),
            result=body.get("result"),
            duration_ms=body.get("duration_ms", 0.0),
            error=body.get("error"),
        )
        store.insert_tool_call(call)
        return JSONResponse({"ok": True})

    @app.post("/api/v1/ingest/error", dependencies=[Depends(auth)])
    async def ingest_error(request: Request):
        body = await request.json()
        from agentblackbox.models import ErrorRecord
        err = ErrorRecord(
            id=body["id"],
            session_id=body["session_id"],
            timestamp=body["timestamp"],
            error_type=body.get("error_type", ""),
            message=body.get("message", ""),
            traceback=body.get("traceback", ""),
        )
        store.insert_error(err)
        return JSONResponse({"ok": True})

    @app.get("/api/v1/health")
    async def health():
        return {"status": "ok", "cloud_mode": api_key is not None}

    return app


# ── DB Helper ──────────────────────────────────────────────────────────────────

class DBHelper:
    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path

    def _conn(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row
        return conn

    def _table_exists(self) -> bool:
        try:
            with self._conn() as c:
                c.execute("SELECT 1 FROM sessions LIMIT 1")
            return True
        except sqlite3.OperationalError:
            return False

    def get_sessions(
        self,
        agent_name: str = "",
        status: str = "",
        date_from: str = "",
        date_to: str = "",
        limit: int = 200,
    ) -> list[dict]:
        if not self._table_exists():
            return []
        q = """
            SELECT s.*,
                COUNT(DISTINCT l.id) AS llm_count,
                COUNT(DISTINCT t.id) AS tool_count
            FROM sessions s
            LEFT JOIN llm_calls l ON s.session_id = l.session_id
            LEFT JOIN tool_calls t ON s.session_id = t.session_id
            WHERE 1=1
        """
        params: list = []
        if agent_name:
            q += " AND s.agent_name = ?"
            params.append(agent_name)
        if status:
            q += " AND s.status = ?"
            params.append(status)
        if date_from:
            try:
                dt = datetime.strptime(date_from, "%Y-%m-%d")
                q += " AND s.start_time >= ?"
                params.append(int(dt.timestamp() * 1e9))
            except ValueError:
                pass
        if date_to:
            try:
                dt = datetime.strptime(date_to, "%Y-%m-%d") + timedelta(days=1)
                q += " AND s.start_time < ?"
                params.append(int(dt.timestamp() * 1e9))
            except ValueError:
                pass
        q += " GROUP BY s.session_id ORDER BY s.start_time DESC LIMIT ?"
        params.append(limit)
        with self._conn() as conn:
            rows = conn.execute(q, params).fetchall()
        return [_enrich_session(dict(r)) for r in rows]

    def get_summary_stats(self) -> dict:
        if not self._table_exists():
            return {"total_sessions": 0, "total_cost": 0.0, "success_rate": 0.0, "avg_duration_ms": 0.0}
        with self._conn() as conn:
            row = conn.execute("""
                SELECT
                    COUNT(*) AS total_sessions,
                    COALESCE(SUM(total_cost_usd), 0) AS total_cost,
                    COALESCE(AVG(CASE WHEN status='success' THEN 1.0 ELSE 0.0 END), 0) AS success_rate,
                    COALESCE(AVG(CASE WHEN end_time IS NOT NULL THEN (end_time - start_time) / 1000000.0 END), 0) AS avg_duration_ms
                FROM sessions
            """).fetchone()
        return dict(row) if row else {}

    def get_distinct_agents(self) -> list[str]:
        if not self._table_exists():
            return []
        with self._conn() as conn:
            rows = conn.execute("SELECT DISTINCT agent_name FROM sessions ORDER BY agent_name").fetchall()
        return [r[0] for r in rows]

    def get_session_detail(self, session_id: str) -> Optional[dict]:
        if not self._table_exists():
            return None
        with self._conn() as conn:
            row = conn.execute("SELECT * FROM sessions WHERE session_id=?", (session_id,)).fetchone()
            if not row:
                return None
            session = _enrich_session(dict(row))

            llm_rows = conn.execute(
                "SELECT * FROM llm_calls WHERE session_id=? ORDER BY timestamp", (session_id,)
            ).fetchall()
            tool_rows = conn.execute(
                "SELECT * FROM tool_calls WHERE session_id=? ORDER BY timestamp", (session_id,)
            ).fetchall()
            error_rows = conn.execute(
                "SELECT * FROM errors WHERE session_id=? ORDER BY timestamp", (session_id,)
            ).fetchall()

        events: list[dict] = []
        for r in llm_rows:
            d = dict(r)
            d["_type"] = "llm"
            d["_dt"] = _fmt_ns(d["timestamp"])
            events.append(d)
        for r in tool_rows:
            d = dict(r)
            d["_type"] = "tool"
            d["_dt"] = _fmt_ns(d["timestamp"])
            d["arguments"] = _try_json(d.get("arguments", "{}"))
            d["result"] = _try_json(d.get("result", "null"))
            events.append(d)
        for r in error_rows:
            d = dict(r)
            d["_type"] = "error"
            d["_dt"] = _fmt_ns(d["timestamp"])
            events.append(d)

        events.sort(key=lambda x: x["timestamp"])

        # Sidebar stats
        model_costs: dict[str, float] = {}
        for r in llm_rows:
            model_costs[r["model"]] = model_costs.get(r["model"], 0.0) + r["cost_usd"]

        tool_counts: dict[str, int] = {}
        for r in tool_rows:
            tool_counts[r["tool_name"]] = tool_counts.get(r["tool_name"], 0) + 1

        return {
            "session": session,
            "events": events,
            "model_costs": model_costs,
            "tool_counts": tool_counts,
        }

    def export_session_json(self, session_id: str) -> Optional[dict]:
        if not self._table_exists():
            return None
        with self._conn() as conn:
            row = conn.execute("SELECT * FROM sessions WHERE session_id=?", (session_id,)).fetchone()
            if not row:
                return None
            session = _enrich_session(dict(row))
            llm_rows = conn.execute(
                "SELECT * FROM llm_calls WHERE session_id=? ORDER BY timestamp", (session_id,)
            ).fetchall()
            tool_rows = conn.execute(
                "SELECT * FROM tool_calls WHERE session_id=? ORDER BY timestamp", (session_id,)
            ).fetchall()
            error_rows = conn.execute(
                "SELECT * FROM errors WHERE session_id=? ORDER BY timestamp", (session_id,)
            ).fetchall()
        return {
            "session": {k: v for k, v in session.items()},
            "llm_calls": [dict(r) for r in llm_rows],
            "tool_calls": [
                {**dict(r), "arguments": _try_json(r["arguments"]), "result": _try_json(r["result"])}
                for r in tool_rows
            ],
            "errors": [dict(r) for r in error_rows],
        }

    def get_analytics_data(self, period: str = "7d") -> dict:
        if not self._table_exists():
            return {"daily": [], "agent_costs": [], "model_costs": [], "period": period}

        now_ns = time.time_ns()
        periods = {"24h": 24 * 3600, "7d": 7 * 24 * 3600, "30d": 30 * 24 * 3600}
        cutoff_ns = now_ns - periods.get(period, 7 * 24 * 3600) * 1_000_000_000

        with self._conn() as conn:
            daily = conn.execute("""
                SELECT date(start_time/1000000000, 'unixepoch') AS day,
                    ROUND(SUM(total_cost_usd), 8) AS cost,
                    COUNT(*) AS sessions
                FROM sessions WHERE start_time > ?
                GROUP BY day ORDER BY day
            """, (cutoff_ns,)).fetchall()

            agent_costs = conn.execute("""
                SELECT agent_name,
                    ROUND(SUM(total_cost_usd), 8) AS cost,
                    COUNT(*) AS sessions,
                    ROUND(AVG(CASE WHEN status='success' THEN 1.0 ELSE 0.0 END) * 100, 1) AS success_rate
                FROM sessions WHERE start_time > ?
                GROUP BY agent_name ORDER BY cost DESC
            """, (cutoff_ns,)).fetchall()

            model_costs = conn.execute("""
                SELECT l.model,
                    ROUND(SUM(l.cost_usd), 8) AS cost,
                    SUM(l.input_tokens + l.output_tokens) AS total_tokens,
                    COUNT(*) AS calls
                FROM llm_calls l
                JOIN sessions s ON l.session_id = s.session_id
                WHERE s.start_time > ?
                GROUP BY l.model ORDER BY cost DESC
            """, (cutoff_ns,)).fetchall()

        return {
            "daily": [dict(r) for r in daily],
            "agent_costs": [dict(r) for r in agent_costs],
            "model_costs": [dict(r) for r in model_costs],
            "period": period,
        }


# ── Helpers ────────────────────────────────────────────────────────────────────

def _enrich_session(s: dict) -> dict:
    s["start_dt"] = datetime.fromtimestamp(s["start_time"] / 1e9).strftime("%Y-%m-%d %H:%M:%S")
    if s.get("end_time"):
        ms = (s["end_time"] - s["start_time"]) / 1e6
        s["duration_ms"] = ms
        s["duration_str"] = _fmt_duration(ms)
    else:
        s["duration_ms"] = None
        s["duration_str"] = "—"
    s["session_id_short"] = s["session_id"][:8]
    return s


def _fmt_duration(ms: float) -> str:
    if ms < 1000:
        return f"{ms:.0f}ms"
    elif ms < 60_000:
        return f"{ms / 1000:.1f}s"
    return f"{ms / 60_000:.1f}m"


def _fmt_ns(ns: int) -> str:
    return datetime.fromtimestamp(ns / 1e9).strftime("%H:%M:%S.%f")[:-3]


def _try_json(s) -> object:
    if s is None:
        return None
    if isinstance(s, (dict, list)):
        return s
    try:
        return json.loads(s)
    except Exception:
        return s


def _pretty_json(value) -> str:
    try:
        return json.dumps(value, indent=2, ensure_ascii=False)
    except Exception:
        return str(value)


def _safe_script_json(value: object) -> str:
    return (
        json.dumps(value)
        .replace("<", "\\u003c")
        .replace(">", "\\u003e")
        .replace("&", "\\u0026")
        .replace("\u2028", "\\u2028")
        .replace("\u2029", "\\u2029")
    )


def _not_found_html(msg: str) -> str:
    safe_msg = html.escape(msg)
    return f'<html><body style="background:#0f1117;color:#e2e8f0;font-family:system-ui;padding:40px"><h1>{safe_msg}</h1><a href="/" style="color:#6366f1">← Back</a></body></html>'
