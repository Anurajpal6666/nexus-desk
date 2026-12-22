#!/usr/bin/env python3
"""
Simple Company Ticket & Staff Assignment Web App (Flask).

Uses the existing untouched `ticket_system` package (Predictor, SQLite DB, config).
Adds:
  - Company staff per department (multiple HR, IT Hardware, IT Access, etc.)
  - Automatic human assignment based on the ML model's predicted class
  - Resolution timer per task: while running, the human is Busy; once time ends,
    the task is marked Resolved and the human becomes Available again.
"""
from __future__ import annotations

import os
import sqlite3
import time
import warnings
from datetime import datetime

from flask import Flask, jsonify, render_template, request

warnings.filterwarnings("ignore", category=UserWarning)

from ticket_system import config
from ticket_system.database import get_db, save_ticket
from ticket_system.predictor import Predictor

app = Flask(
    __name__,
    template_folder=str(config.BASE_DIR / "templates"),
    static_folder=str(config.BASE_DIR / "static"),
)
app.config["SEND_FILE_MAX_AGE_DEFAULT"] = 3600
app.config["TEMPLATES_AUTO_RELOAD"] = True


@app.after_request
def _add_perf_headers(response):
    if request.path.startswith("/static/"):
        response.headers["Cache-Control"] = "public, max-age=3600"
    elif request.path.startswith("/api/"):
        response.headers["Cache-Control"] = "no-store"
    return response

# Load existing trained PyTorch + TF-IDF model once (without modifying ticket_system)
_predictor: Predictor | None = None
_predictor_error: str | None = None
try:
    _predictor = Predictor()
except Exception as exc:  # pragma: no cover
    _predictor_error = str(exc)

# Default resolution time in seconds by predicted priority (can be overridden in form)
DEFAULT_DURATION_BY_PRIORITY = {
    "High": 45,
    "Critical": 45,
    "Medium": 30,
    "Low": 20,
}

# Initial company roster across all departments from config.DEPARTMENT_MAP
DEFAULT_STAFF = [
    # Human Resources (HR Support)
    ("Priya Sharma", "Human Resources", "HR Specialist"),
    ("Rahul Verma", "Human Resources", "HR Coordinator"),
    ("Ananya Nair", "Human Resources", "Payroll & Benefits HR"),
    # IT Hardware Support (Hardware)
    ("Vikram Patel", "IT Hardware Support", "Hardware Engineer"),
    ("Sneha Kulkarni", "IT Hardware Support", "Desktop Support Tech"),
    ("Arjun Mehta", "IT Hardware Support", "Field IT Technician"),
    # IT Access & Identity (Access)
    ("Rohan Deshmukh", "IT Access & Identity", "IAM Engineer"),
    ("Neha Gupta", "IT Access & Identity", "Access Support Analyst"),
    ("Karthik Iyer", "IT Access & Identity", "Security Access Tech"),
    # IT Admin Team (Administrative rights)
    ("Siddharth Rao", "IT Admin Team", "Systems Administrator"),
    ("Meera Joshi", "IT Admin Team", "IT Operations Admin"),
    # IT Storage & Cloud (Storage)
    ("Amit Kumar", "IT Storage & Cloud", "Cloud Storage Engineer"),
    ("Divya Menon", "IT Storage & Cloud", "Backup & Storage Admin"),
    # Procurement Department (Purchase)
    ("Karan Malhotra", "Procurement Department", "Procurement Officer"),
    ("Pooja Reddy", "Procurement Department", "Vendor Coordinator"),
    # Project Operations (Internal Project)
    ("Nikhil Kapoor", "Project Operations", "Project Coordinator"),
    ("Ritu Bansal", "Project Operations", "Operations Analyst"),
    # General Helpdesk (Miscellaneous)
    ("Aditya Singh", "General Helpdesk", "Support Associate"),
    ("Tanvi Chawla", "General Helpdesk", "Service Desk Agent"),
]


def _init_workforce_tables(conn: sqlite3.Connection) -> None:
    """Create helper tables for staff & task timers without altering it_tickets."""
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS company_staff (
            staff_id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT NOT NULL,
            department TEXT NOT NULL,
            role TEXT NOT NULL,
            status TEXT NOT NULL DEFAULT 'Available',
            current_ticket_id INTEGER,
            busy_until REAL,
            resolved_count INTEGER NOT NULL DEFAULT 0
        )
        """
    )
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS ticket_work (
            ticket_id INTEGER PRIMARY KEY,
            routed_department TEXT NOT NULL,
            assigned_staff_id INTEGER,
            assigned_staff_name TEXT,
            duration_seconds INTEGER NOT NULL DEFAULT 30,
            started_at REAL,
            resolve_at REAL,
            work_status TEXT NOT NULL DEFAULT 'Queued'
        )
        """
    )
    count = conn.execute("SELECT COUNT(*) FROM company_staff").fetchone()[0]
    if count == 0:
        conn.executemany(
            "INSERT INTO company_staff (name, department, role) VALUES (?, ?, ?)",
            DEFAULT_STAFF,
        )
    conn.commit()


def _get_conn() -> sqlite3.Connection:
    conn = get_db()
    conn.row_factory = sqlite3.Row
    _init_workforce_tables(conn)
    return conn


def _find_available_staff(conn: sqlite3.Connection, department: str) -> sqlite3.Row | None:
    """Pick the available human in the department with the fewest resolved tasks so far."""
    row = conn.execute(
        """
        SELECT * FROM company_staff
        WHERE department = ? AND status = 'Available'
        ORDER BY resolved_count ASC, staff_id ASC
        LIMIT 1
        """,
        (department,),
    ).fetchone()
    if row:
        return row
    # Fallback to General Helpdesk if a custom/unknown department has no staff at all
    total_in_dept = conn.execute(
        "SELECT COUNT(*) FROM company_staff WHERE department = ?",
        (department,),
    ).fetchone()[0]
    if total_in_dept == 0:
        return conn.execute(
            """
            SELECT * FROM company_staff
            WHERE department = 'General Helpdesk' AND status = 'Available'
            ORDER BY resolved_count ASC, staff_id ASC
            LIMIT 1
            """
        ).fetchone()
    return None


def _sync_timers(conn: sqlite3.Connection) -> None:
    """
    1. Complete any active tasks whose resolve_at timestamp has passed, freeing the human.
    2. Assign any queued tasks if a human in their department is now available.
    """
    now = time.time()

    # Step 1: Finish expired tasks & free their assigned humans
    expired = conn.execute(
        """
        SELECT ticket_id, assigned_staff_id
        FROM ticket_work
        WHERE work_status = 'In Progress' AND resolve_at IS NOT NULL AND resolve_at <= ?
        """,
        (now,),
    ).fetchall()

    for row in expired:
        tid = row["ticket_id"]
        sid = row["assigned_staff_id"]
        conn.execute(
            "UPDATE ticket_work SET work_status = 'Resolved' WHERE ticket_id = ?",
            (tid,),
        )
        conn.execute(
            "UPDATE it_tickets SET status = 'Resolved' WHERE ticket_id = ?",
            (tid,),
        )
        if sid is not None:
            conn.execute(
                """
                UPDATE company_staff
                SET status = 'Available',
                    current_ticket_id = NULL,
                    busy_until = NULL,
                    resolved_count = resolved_count + 1
                WHERE staff_id = ?
                """,
                (sid,),
            )

    # Step 2: Assign queued tickets to newly available humans
    queued = conn.execute(
        """
        SELECT ticket_id, routed_department, duration_seconds
        FROM ticket_work
        WHERE work_status = 'Queued'
        ORDER BY ticket_id ASC
        """
    ).fetchall()

    for row in queued:
        staff = _find_available_staff(conn, row["routed_department"])
        if not staff:
            continue
        duration = int(row["duration_seconds"] or 30)
        resolve_at = now + duration
        conn.execute(
            """
            UPDATE ticket_work
            SET assigned_staff_id = ?,
                assigned_staff_name = ?,
                started_at = ?,
                resolve_at = ?,
                work_status = 'In Progress'
            WHERE ticket_id = ?
            """,
            (staff["staff_id"], staff["name"], now, resolve_at, row["ticket_id"]),
        )
        conn.execute(
            "UPDATE it_tickets SET department = ?, status = 'In Progress' WHERE ticket_id = ?",
            (staff["department"], row["ticket_id"]),
        )
        conn.execute(
            """
            UPDATE company_staff
            SET status = 'Busy',
                current_ticket_id = ?,
                busy_until = ?
            WHERE staff_id = ?
            """,
            (row["ticket_id"], resolve_at, staff["staff_id"]),
        )

    conn.commit()


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/state", methods=["GET"])
def api_state():
    conn = _get_conn()
    try:
        _sync_timers(conn)
        now = time.time()

        ticket_rows = conn.execute(
            """
            SELECT t.ticket_id, t.problem, t.topic_group,
                   t.sub_confidence, t.priority, t.priority_reason,
                   t.reason_confidence, t.department, t.status, t.created_at,
                   w.routed_department, w.assigned_staff_id, w.assigned_staff_name,
                   w.duration_seconds, w.started_at, w.resolve_at, w.work_status
            FROM it_tickets t
            LEFT JOIN ticket_work w ON t.ticket_id = w.ticket_id
            ORDER BY t.ticket_id DESC
            """
        ).fetchall()

        tickets = []
        for r in ticket_rows:
            item = dict(r)
            work_status = item.get("work_status") or item.get("status") or "Open"
            resolve_at = item.get("resolve_at")
            remaining = 0
            if work_status == "In Progress" and resolve_at:
                remaining = max(0, int(round(resolve_at - now)))
            item["display_department"] = item.get("routed_department") or item.get("department") or "General Helpdesk"
            item["display_status"] = work_status
            item["remaining_seconds"] = remaining
            tickets.append(item)

        staff_rows = conn.execute(
            """
            SELECT staff_id, name, department, role, status,
                   current_ticket_id, busy_until, resolved_count
            FROM company_staff
            ORDER BY department ASC, staff_id ASC
            """
        ).fetchall()

        staff = []
        for s in staff_rows:
            d = dict(s)
            busy_until = d.get("busy_until")
            d["free_in_seconds"] = (
                max(0, int(round(busy_until - now)))
                if d["status"] == "Busy" and busy_until
                else 0
            )
            staff.append(d)

        departments = list(dict.fromkeys(config.DEPARTMENT_MAP.values()))
        available_count = sum(1 for s in staff if s["status"] == "Available")
        busy_count = sum(1 for s in staff if s["status"] == "Busy")
        in_progress_count = sum(1 for t in tickets if t["display_status"] == "In Progress")
        queued_count = sum(1 for t in tickets if t["display_status"] == "Queued")
        resolved_count = sum(1 for t in tickets if t["display_status"] == "Resolved")

        return jsonify(
            {
                "server_time": now,
                "model_loaded": _predictor is not None,
                "model_error": _predictor_error,
                "departments": departments,
                "stats": {
                    "total_tickets": len(tickets),
                    "in_progress": in_progress_count,
                    "queued": queued_count,
                    "resolved": resolved_count,
                    "staff_available": available_count,
                    "staff_busy": busy_count,
                    "staff_total": len(staff),
                },
                "tickets": tickets,
                "staff": staff,
            }
        )
    finally:
        conn.close()


@app.route("/api/tickets", methods=["POST"])
def api_create_ticket():
    if _predictor is None:
        return jsonify({"error": f"AI model not loaded: {_predictor_error}"}), 503

    data = request.get_json(silent=True) or {}
    problem = str(data.get("ticket", "")).strip()
    if not problem:
        return jsonify({"error": "Please enter a problem description."}), 400

    custom_duration = data.get("duration_seconds")
    duration_override: int | None = None
    if custom_duration not in (None, "", "auto"):
        try:
            duration_override = max(5, min(3600, int(custom_duration)))
        except (TypeError, ValueError):
            return jsonify({"error": "Duration must be a number of seconds (5 to 3600)."}), 400

    conn = _get_conn()
    try:
        _sync_timers(conn)

        # Prevent duplicate exact text (matches ticket_system.database.save_ticket)
        existing = conn.execute(
            "SELECT ticket_id FROM it_tickets WHERE LOWER(problem) = LOWER(?)",
            (problem,),
        ).fetchone()
        if existing:
            return jsonify(
                {
                    "error": f"This exact ticket already exists as Ticket #{existing['ticket_id']}. Please describe a new task."
                }
            ), 409

        # 1. Classify and save using the user's untouched backend function
        ticket_id = save_ticket(conn, _predictor, problem)
        if not ticket_id:
            return jsonify({"error": "Could not save ticket."}), 400

        saved = conn.execute(
            "SELECT * FROM it_tickets WHERE ticket_id = ?",
            (ticket_id,),
        ).fetchone()

        # 2. Map predicted class (topic_group) to company department
        topic_group = saved["topic_group"] or "Miscellaneous"
        department = config.DEPARTMENT_MAP.get(topic_group, "General Helpdesk")
        priority = saved["priority"] or "Medium"
        priority_reason = saved["priority_reason"] or ""
        duration = duration_override or DEFAULT_DURATION_BY_PRIORITY.get(priority, 30)

        # 3. Assign an available human from that department (or queue if all busy)
        staff = _find_available_staff(conn, department)
        now = time.time()

        if staff:
            resolve_at = now + duration
            conn.execute(
                """
                INSERT INTO ticket_work (
                    ticket_id, routed_department, assigned_staff_id, assigned_staff_name,
                    duration_seconds, started_at, resolve_at, work_status
                ) VALUES (?, ?, ?, ?, ?, ?, ?, 'In Progress')
                """,
                (ticket_id, department, staff["staff_id"], staff["name"], duration, now, resolve_at),
            )
            conn.execute(
                "UPDATE it_tickets SET department = ?, status = 'In Progress' WHERE ticket_id = ?",
                (department, ticket_id),
            )
            conn.execute(
                """
                UPDATE company_staff
                SET status = 'Busy', current_ticket_id = ?, busy_until = ?
                WHERE staff_id = ?
                """,
                (ticket_id, resolve_at, staff["staff_id"]),
            )
            reason_part = f" ({priority_reason})" if priority_reason else ""
            message = (
                f"Ticket #{ticket_id}: {topic_group} → {department} · {priority} priority{reason_part}. "
                f"Assigned to {staff['name']} ({duration}s)."
            )
        else:
            conn.execute(
                """
                INSERT INTO ticket_work (
                    ticket_id, routed_department, assigned_staff_id, assigned_staff_name,
                    duration_seconds, started_at, resolve_at, work_status
                ) VALUES (?, ?, NULL, NULL, ?, NULL, NULL, 'Queued')
                """,
                (ticket_id, department, duration),
            )
            conn.execute(
                "UPDATE it_tickets SET department = ?, status = 'Queued' WHERE ticket_id = ?",
                (department, ticket_id),
            )
            reason_part = f" ({priority_reason})" if priority_reason else ""
            message = (
                f"Ticket #{ticket_id}: {topic_group} → {department} · {priority} priority{reason_part}. "
                f"All staff are busy — queued for the next available member."
            )

        conn.commit()
        return jsonify(
            {
                "ticket_id": ticket_id,
                "topic_group": topic_group,
                "priority": priority,
                "priority_reason": priority_reason,
                "department": department,
                "assigned_to": staff["name"] if staff else None,
                "duration_seconds": duration,
                "status": "In Progress" if staff else "Queued",
                "message": message,
            }
        ), 201
    finally:
        conn.close()


@app.route("/api/tickets/<int:ticket_id>/complete", methods=["POST"])
def api_complete_ticket(ticket_id: int):
    """Manually mark a ticket as resolved right now and free the assigned human."""
    conn = _get_conn()
    try:
        work = conn.execute(
            "SELECT * FROM ticket_work WHERE ticket_id = ?",
            (ticket_id,),
        ).fetchone()
        if not work:
            return jsonify({"error": "Ticket not found."}), 404

        if work["work_status"] != "Resolved":
            conn.execute(
                "UPDATE ticket_work SET work_status = 'Resolved', resolve_at = ? WHERE ticket_id = ?",
                (time.time(), ticket_id),
            )
            conn.execute(
                "UPDATE it_tickets SET status = 'Resolved' WHERE ticket_id = ?",
                (ticket_id,),
            )
            if work["assigned_staff_id"] is not None:
                conn.execute(
                    """
                    UPDATE company_staff
                    SET status = 'Available',
                        current_ticket_id = NULL,
                        busy_until = NULL,
                        resolved_count = resolved_count + 1
                    WHERE staff_id = ?
                    """,
                    (work["assigned_staff_id"],),
                )
            conn.commit()
            _sync_timers(conn)

        return jsonify({"ok": True, "ticket_id": ticket_id})
    finally:
        conn.close()


@app.route("/api/tickets/<int:ticket_id>", methods=["DELETE"])
def api_delete_ticket(ticket_id: int):
    conn = _get_conn()
    try:
        work = conn.execute(
            "SELECT assigned_staff_id, work_status FROM ticket_work WHERE ticket_id = ?",
            (ticket_id,),
        ).fetchone()
        if work and work["work_status"] == "In Progress" and work["assigned_staff_id"] is not None:
            conn.execute(
                """
                UPDATE company_staff
                SET status = 'Available', current_ticket_id = NULL, busy_until = NULL
                WHERE staff_id = ?
                """,
                (work["assigned_staff_id"],),
            )
        conn.execute("DELETE FROM ticket_work WHERE ticket_id = ?", (ticket_id,))
        conn.execute("DELETE FROM it_tickets WHERE ticket_id = ?", (ticket_id,))
        conn.commit()
        _sync_timers(conn)
        return jsonify({"deleted": True, "ticket_id": ticket_id})
    finally:
        conn.close()


@app.route("/api/staff", methods=["POST"])
def api_add_staff():
    data = request.get_json(silent=True) or {}
    name = str(data.get("name", "")).strip()
    department = str(data.get("department", "")).strip()
    role = str(data.get("role", "")).strip() or "Support Specialist"

    if not name or not department:
        return jsonify({"error": "Name and department are required."}), 400

    conn = _get_conn()
    try:
        cur = conn.execute(
            "INSERT INTO company_staff (name, department, role) VALUES (?, ?, ?)",
            (name, department, role),
        )
        conn.commit()
        _sync_timers(conn)
        return jsonify({"staff_id": cur.lastrowid, "name": name, "department": department, "role": role}), 201
    finally:
        conn.close()


@app.route("/predict", methods=["POST"])
def predict_compat():
    """Keep compatibility with POST /predict."""
    if _predictor is None:
        return jsonify({"error": f"AI model not loaded: {_predictor_error}"}), 503
    data = request.get_json(silent=True) or {}
    raw_text = str(data.get("ticket", "")).strip()
    if not raw_text:
        return jsonify({"error": "No ticket text provided"}), 400
    return jsonify(_predictor.predict(raw_text))


if __name__ == "__main__":
    host = os.getenv("FLASK_HOST", "127.0.0.1")
    port = int(os.getenv("FLASK_PORT", "5000"))
    print(f"\n  Company Ticket System running at http://{host}:{port}\n")
    app.run(host=host, port=port, debug=False)
