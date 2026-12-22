"""SQLite ticket storage for NEXUS Desk (3-model compatible)."""
import sqlite3

from . import config

CREATE_TABLE_SQL = """
CREATE TABLE IF NOT EXISTS it_tickets (
    ticket_id INTEGER PRIMARY KEY AUTOINCREMENT,
    problem TEXT NOT NULL UNIQUE,
    topic_group TEXT,
    sub_confidence REAL,
    priority TEXT,
    priority_reason TEXT,
    reason_confidence REAL,
    department TEXT,
    status TEXT DEFAULT 'Open',
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
)
"""


def get_db():
    """Open SQLite database and ensure the it_tickets table exists."""
    conn = sqlite3.connect(config.DB_PATH)
    conn.execute(CREATE_TABLE_SQL)
    conn.commit()
    return conn


def save_ticket(conn, predictor, problem_text):
    """Classify a ticket with the 3-model predictor and save it to SQLite."""
    clean_input = problem_text.strip()
    if not clean_input:
        print("Empty ticket text.")
        return None

    existing = conn.execute(
        "SELECT ticket_id FROM it_tickets WHERE LOWER(problem) = LOWER(?)",
        (clean_input,),
    ).fetchone()
    if existing:
        print(f"Duplicate! Already saved as ticket_id={existing[0]}")
        return existing[0]

    result = predictor.predict(clean_input)

    cur = conn.execute(
        """
        INSERT INTO it_tickets (
            problem, topic_group, sub_confidence,
            priority, priority_reason, reason_confidence,
            department, status
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            clean_input,
            result["topic_group"],
            result["category_confidence"],
            result["priority"],
            result["priority_reason"],
            result["reason_confidence"],
            result["department"],
            result["status"],
        ),
    )
    conn.commit()
    new_id = cur.lastrowid
    print(
        f"Saved ticket_id={new_id} | {result['topic_group']} -> {result['department']} | "
        f"Priority: {result['priority']} ({result['priority_reason']})"
    )
    return new_id


def get_ticket(conn, ticket_id):
    """Fetch a single ticket row as a dict."""
    conn.row_factory = sqlite3.Row
    row = conn.execute(
        """
        SELECT ticket_id, problem, topic_group, sub_confidence,
               priority, priority_reason, reason_confidence,
               department, status, created_at
        FROM it_tickets
        WHERE ticket_id = ?
        """,
        (ticket_id,),
    ).fetchone()
    return dict(row) if row else None


def list_tickets(conn):
    """Print all saved tickets in a clean table."""
    rows = conn.execute(
        """
        SELECT ticket_id, topic_group, priority, priority_reason, department, status, problem
        FROM it_tickets
        ORDER BY ticket_id
        """
    ).fetchall()
    if not rows:
        print("No tickets saved.")
        return

    print(
        f"{'ID':<4}{'Topic':<22}{'Priority':<9}{'Reason':<36}"
        f"{'Department':<23}{'Status':<15}Problem"
    )
    print("-" * 135)
    for tid, topic, priority, reason, dept, status, problem in rows:
        print(
            f"{tid:<4}{(topic or ''):<22}{(priority or ''):<9}{(reason or '')[:34]:<36}"
            f"{(dept or ''):<23}{(status or ''):<15}{problem}"
        )
