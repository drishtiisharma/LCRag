
import sqlite3
from pathlib import Path

DB_PATH = Path(__file__).parent.parent / "data" / "app.db"


def get_connection():
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)

    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")

    return conn


def initialize_db():
    with get_connection() as conn:

        conn.executescript("""
            CREATE TABLE IF NOT EXISTS projects (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                name TEXT NOT NULL,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            );

            CREATE TABLE IF NOT EXISTS chats (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                title TEXT NOT NULL DEFAULT 'New Chat',
                project_id INTEGER,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY(project_id)
                    REFERENCES projects(id)
                    ON DELETE SET NULL
            );

            CREATE TABLE IF NOT EXISTS messages (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                chat_id INTEGER NOT NULL,
                role TEXT NOT NULL,
                content TEXT NOT NULL,
                sources TEXT,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY(chat_id)
                    REFERENCES chats(id)
                    ON DELETE CASCADE
            );
        """)


def create_project(name):
    with get_connection() as conn:
        cursor = conn.execute(
            "INSERT INTO projects (name) VALUES (?)",
            (name,)
        )
        return cursor.lastrowid


def get_projects():
    with get_connection() as conn:
        return conn.execute(
            "SELECT * FROM projects ORDER BY created_at DESC"
        ).fetchall()


def rename_project(project_id, name):
    with get_connection() as conn:
        conn.execute(
            "UPDATE projects SET name = ? WHERE id = ?",
            (name, project_id)
        )


def delete_project(project_id):
    with get_connection() as conn:
        conn.execute(
            "DELETE FROM projects WHERE id = ?",
            (project_id,)
        )


def create_chat(title="New Chat", project_id=None):
    with get_connection() as conn:
        cursor = conn.execute(
            "INSERT INTO chats (title, project_id) VALUES (?, ?)",
            (title, project_id)
        )
        return cursor.lastrowid


def get_chats(project_id=None):
    with get_connection() as conn:

        if project_id is None:
            return conn.execute(
                """
                SELECT * FROM chats
                WHERE project_id IS NULL
                ORDER BY updated_at DESC
                """
            ).fetchall()

        return conn.execute(
            """
            SELECT * FROM chats
            WHERE project_id = ?
            ORDER BY updated_at DESC
            """,
            (project_id,)
        ).fetchall()


def get_chat(chat_id):
    with get_connection() as conn:
        return conn.execute(
            "SELECT * FROM chats WHERE id = ?",
            (chat_id,)
        ).fetchone()


def rename_chat(chat_id, title):
    with get_connection() as conn:
        conn.execute(
            """
            UPDATE chats
            SET title = ?, updated_at = CURRENT_TIMESTAMP
            WHERE id = ?
            """,
            (title, chat_id)
        )


def delete_chat(chat_id):
    with get_connection() as conn:
        conn.execute(
            "DELETE FROM chats WHERE id = ?",
            (chat_id,)
        )


def save_message(chat_id, role, content, sources=None):
    with get_connection() as conn:
        conn.execute(
            """
            INSERT INTO messages (chat_id, role, content, sources)
            VALUES (?, ?, ?, ?)
            """,
            (chat_id, role, content, sources)
        )

        conn.execute(
            """
            UPDATE chats
            SET updated_at = CURRENT_TIMESTAMP
            WHERE id = ?
            """,
            (chat_id,)
        )


def get_messages(chat_id):
    with get_connection() as conn:
        return conn.execute(
            """
            SELECT * FROM messages
            WHERE chat_id = ?
            ORDER BY id ASC
            """,
            (chat_id,)
        ).fetchall()
