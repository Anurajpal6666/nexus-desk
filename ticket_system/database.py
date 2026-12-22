"""SQLite ticket storage with automatic department routing."""
import sqlite3

from . import config

CREATE_TABLE_SQL = """
CREATE TABLE IF NOT EXISTS it_tickets (
    ticket_id INTEGER PRIMARY KEY AUTOINCREMENT,
    problem TEXT NOT NULL UNIQUE,
    topic_group TEXT,
    subcategory TEXT,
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
    conn = sqlite3.connect(config.DB_PATH)
    # Migrate gracefully if an older single-model schema exists in support.db
    cols = {row[1] for row in conn.execute("PRAGMA table_info(it_tickets)").fetchall()}
    if cols and "topic_group" not in cols:
        conn.execute("ALTER TABLE it_tickets RENAME TO it_tickets_legacy")
        conn.commit()
    conn.execute(CREATE_TABLE_SQL)
    conn.commit()
    return conn


def save_ticket(conn, predictor, problem_text):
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
            problem, topic_group, subcategory, sub_confidence,
            priority, priority_reason, reason_confidence, department, status
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            clean_input,
            result["topic_group"],
            result["subcategory"],
            result["category_confidence"],
            result["priority"],
            result["priority_reason"],
            result["priority_confidence"],
            result["department"],
            result["status"],
        ),
    )
    conn.commit()
    new_id = cur.lastrowid
    print(
        f"Saved ticket_id={new_id} | {result['topic_group']} ({result['subcategory']}) -> "
        f"{result['department']} | Priority: {result['priority']} "
        f"(Cat: {result['category_confidence']}%, Prio: {result['priority_confidence']}%)"
    )
    return new_id


def list_tickets(conn):
    rows = conn.execute(
        """
        SELECT ticket_id, topic_group, subcategory, priority, department, status, problem
        FROM it_tickets
        ORDER BY ticket_id
        """
    ).fetchall()
    if not rows:
        print("No tickets saved.")
        return
    print(
        f"{'ID':<4}{'Topic':<22}{'Subcategory':<32}{'Priority':<9}"
        f"{'Department':<23}{'Status':<15}Problem"
    )
    print("-" * 120)
    for tid, topic, subcat, priority, dept, status, problem in rows:
        print(
            f"{tid:<4}{(topic or ''):<22}{(subcat or ''):<32}{(priority or ''):<9}"
            f"{(dept or ''):<23}{(status or ''):<15}{problem}"
        )
