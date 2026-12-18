
import os
import sqlite3
from contextlib import contextmanager

# Explicit, configurable database path.
# Default: student.db in the same folder as this file (the project folder).
# Override with the CAMPUSIQ_DB_PATH environment variable.
DB_PATH = os.environ.get(
    "CAMPUSIQ_DB_PATH",
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "student.db"),
)


@contextmanager
def get_connection():
    """Open a SQLite connection and close it reliably, even on exceptions.

    Usage:
        with get_connection() as conn:
            conn.execute(...)
    The connection is closed automatically when the block exits.
    """
    conn = sqlite3.connect(DB_PATH)
    try:
        yield conn
    finally:
        conn.close()


def initialize_database():
    """Create tables and seed the four starter courses when the table is empty."""
    with get_connection() as conn:
        cursor = conn.cursor()

        cursor.execute("""
            CREATE TABLE IF NOT EXISTS courses (
                course_id INTEGER PRIMARY KEY AUTOINCREMENT,
                course_name TEXT,
                description TEXT,
                duration TEXT,
                min_cgpa REAL,
                allowed_branches TEXT,
                max_backlogs INTEGER
            )
        """)

        cursor.execute("""
            CREATE TABLE IF NOT EXISTS tickets (
                ticket_id INTEGER PRIMARY KEY AUTOINCREMENT,
                student_name TEXT,
                email TEXT,
                issue TEXT,
                status TEXT DEFAULT 'Open'
            )
        """)

        cursor.execute("SELECT COUNT(*) FROM courses")
        if cursor.fetchone()[0] == 0:
            courses = [
                (
                    "Python Programming",
                    "Learn Python from basics to advanced",
                    "6 Weeks",
                    6.0,
                    "CSE,ISE,AIML,ECE",
                    5,
                ),
                (
                    "Java Full Stack Development",
                    "Java, Spring Boot, React and MySQL",
                    "12 Weeks",
                    6.5,
                    "CSE,ISE,AIML",
                    2,
                ),
                (
                    "Artificial Intelligence",
                    "Machine Learning, Deep Learning and GenAI",
                    "10 Weeks",
                    7.0,
                    "CSE,ISE,AIML,ECE",
                    1,
                ),
                (
                    "Data Analytics",
                    "Python, SQL, Power BI and Statistics",
                    "8 Weeks",
                    6.0,
                    "CSE,ISE,AIML,ECE,EEE",
                    5,
                ),
            ]
            cursor.executemany(
                """
                INSERT INTO courses
                (course_name, description, duration, min_cgpa, allowed_branches, max_backlogs)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                courses,
            )

        conn.commit()


if __name__ == "__main__":
    initialize_database()
    print("Database initialized successfully!")
