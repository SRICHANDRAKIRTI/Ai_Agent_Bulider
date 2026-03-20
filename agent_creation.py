"""Python equivalent of the JavaScript agent creation flow.

This module mirrors the behavior in backend/src/server.js + backend/src/db.js:
- validate create-agent payload
- generate agent id
- insert into SQLite agents table
- initialize empty agent_history row
"""

from __future__ import annotations
import random
import sqlite3
import string
import time
from datetime import datetime, timezone
from typing import Any, Dict, Optional, Tuple


def generate_id() -> str:
    suffix = "".join(random.choices(string.ascii_lowercase + string.digits, k=6))
    return f"agent_{int(time.time() * 1000)}_{suffix}"


def validate_create_agent_input(body: Dict[str, Any]) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
    name = body.get("name", "")
    role = body.get("role", "")
    model = body.get("model", "")
    system_prompt = body.get("systemPrompt", "")
    auto_delete = bool(body.get("autoDelete", False))

    if not isinstance(name, str):
        name = ""
    if not isinstance(role, str):
        role = ""
    if not isinstance(model, str):
        model = ""
    if not isinstance(system_prompt, str):
        system_prompt = ""

    name = name.strip()
    role = role.strip()
    model = model.strip()
    system_prompt = system_prompt.strip()

    if not name or not role or not model:
        return None, "name, role, and model are required."

    return {
        "name": name,
        "role": role,
        "model": model,
        "systemPrompt": system_prompt,
        "autoDelete": auto_delete,
    }, None


def map_agent_row(row: sqlite3.Row) -> Dict[str, Any]:
    return {
        "id": row["id"],
        "name": row["name"],
        "role": row["role"],
        "model": row["model"],
        "systemPrompt": row["system_prompt"],
        "status": row["status"],
        "autoDelete": bool(row["auto_delete"]),
        "createdAt": row["created_at"],
        "lastRunAt": row["last_run_at"],
    }


def get_agent_by_id(conn: sqlite3.Connection, agent_id: str) -> Optional[Dict[str, Any]]:
    conn.row_factory = sqlite3.Row
    row = conn.execute("SELECT * FROM agents WHERE id = ?", (agent_id,)).fetchone()
    if row is None:
        return None
    return map_agent_row(row)


def create_agent(conn: sqlite3.Connection, agent: Dict[str, Any]) -> Dict[str, Any]:
    conn.execute(
        """
        INSERT INTO agents (
          id, name, role, model, system_prompt, status, auto_delete, created_at, last_run_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            agent["id"],
            agent["name"],
            agent["role"],
            agent["model"],
            agent["systemPrompt"],
            agent["status"],
            1 if agent["autoDelete"] else 0,
            agent["createdAt"],
            agent["lastRunAt"],
        ),
    )

    conn.execute(
        "INSERT OR REPLACE INTO agent_history (agent_id, messages_json) VALUES (?, ?)",
        (agent["id"], "[]"),
    )

    conn.commit()
    saved = get_agent_by_id(conn, agent["id"])
    if saved is None:
        raise RuntimeError("Failed to read created agent from database.")
    return saved


def create_agent_from_payload(conn: sqlite3.Connection, payload: Dict[str, Any]) -> Dict[str, Any]:
    parsed, error = validate_create_agent_input(payload)
    if error:
        raise ValueError(error)

    assert parsed is not None
    now_iso = datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
    agent = {
        "id": generate_id(),
        **parsed,
        "status": "idle",
        "createdAt": now_iso,
        "lastRunAt": None,
    }
    return create_agent(conn, agent)
