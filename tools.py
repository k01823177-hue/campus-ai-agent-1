import re
from langchain.tools import tool
from database import DB_PATH, get_connection

EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")
CGPA_MIN = 0.0
CGPA_MAX = 10.0


def _escape_like(text: str) -> str:
    """Escape SQL LIKE wildcards so a user-typed % or _ is literal."""
    return text.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")


@tool
def search_courses(keyword: str) -> str:
    """Search available courses by course name or description keyword.

    Matches are case-insensitive. LIKE wildcards in the keyword are escaped so
    they match literally. Returns course ID, name, description, duration and
    minimum CGPA for every match, or a clear "No matching courses found"
    message when nothing matches.
    """
    if not keyword or not keyword.strip():
        return "Please enter a keyword to search for courses."

    safe = _escape_like(keyword.strip())
    like = f"%{safe}%"
    with get_connection() as conn:
        cursor = conn.cursor()
        cursor.execute(
            """
            SELECT course_id, course_name, description, duration, min_cgpa
            FROM courses
            WHERE (course_name LIKE ? ESCAPE '\\' OR description LIKE ? ESCAPE '\\')
            ORDER BY course_id
            """,
            (like, like),
        )
        results = cursor.fetchall()

    if not results:
        return "No matching courses found."

    lines = ["Available Courses:"]
    for course_id, name, description, duration, min_cgpa in results:
        lines.append(
            f"- Course ID: {course_id} | {name} | {description} | "
            f"Duration: {duration} | Min CGPA: {min_cgpa}"
        )
    return "\n".join(lines)


@tool
def check_eligibility(course_name: str, branch: str, cgpa: float, backlogs: int) -> str:
    """Check whether a student is eligible for a course.

    Compares the student's branch, CGPA and backlog count against the
    course's stored criteria (allowed branches, minimum CGPA, maximum
    backlogs). Branch matching is trimmed and case-normalized. Returns
    the decision together with the applicable criteria. The decision is
    computed entirely from database data; the model never calculates it.
    """
    # ---- input validation ----
    if not course_name or not course_name.strip():
        return "Please specify a course name."
    if not branch or not branch.strip():
        return "Please specify your branch."

    try:
        cgpa = float(cgpa)
    except (TypeError, ValueError):
        return "CGPA must be a number between 0 and 10."
    if cgpa < CGPA_MIN or cgpa > CGPA_MAX:
        return f"CGPA must be between {CGPA_MIN} and {CGPA_MAX}."

    try:
        backlogs = int(backlogs)
    except (TypeError, ValueError):
        return "Backlog count must be a whole number."
    if backlogs < 0:
        return "Backlog count cannot be negative."

    name = course_name.strip()
    with get_connection() as conn:
        cursor = conn.cursor()

        # Prefer an exact, case-insensitive name match so a precise course
        # name never triggers unnecessary disambiguation.
        cursor.execute(
            """
            SELECT course_id, course_name, min_cgpa, allowed_branches, max_backlogs
            FROM courses
            WHERE lower(course_name) = lower(?)
            ORDER BY course_id
            """,
            (name,),
        )
        matches = cursor.fetchall()
        used_substring = False
        if not matches:
            cursor.execute(
                """
                SELECT course_id, course_name, min_cgpa, allowed_branches, max_backlogs
                FROM courses
                WHERE course_name LIKE ? ESCAPE '\\'
                ORDER BY course_id
                """,
                (f"%{_escape_like(name)}%",),
            )
            matches = cursor.fetchall()
            used_substring = True

    if not matches:
        return "Course not found."

    if len(matches) > 1:
        options = "\n".join(f"- {m[1]} (ID: {m[0]})" for m in matches)
        hint = "" if used_substring else " (multiple exact matches)"
        return (
            f"I found multiple courses matching '{name}'{hint}. "
            f"Please specify the exact course:\n{options}"
        )

    _, course_title, min_cgpa, allowed_branches, max_backlogs = matches[0]
    branches = [
        b.strip().upper()
        for b in (allowed_branches or "").split(",")
        if b.strip()
    ]
    student_branch = branch.strip().upper()

    failed = []
    if branches and student_branch not in branches:
        failed.append(
            f"branch '{branch.strip()}' (allowed branches: {', '.join(branches) or 'none configured'})"
        )
    elif not branches:
        failed.append("no allowed branches are configured for this course")
    if cgpa < min_cgpa:
        failed.append(f"CGPA {cgpa} (minimum required: {min_cgpa})")
    if backlogs > max_backlogs:
        failed.append(f"backlogs {backlogs} (maximum allowed: {max_backlogs})")

    if failed:
        return (
            f"Not eligible for '{course_title}'.\n"
            f"Criteria: branch in [{', '.join(branches) or 'none configured'}], "
            f"minimum CGPA {min_cgpa}, maximum backlogs {max_backlogs}.\n"
            f"Criteria not met: {'; '.join(failed)}."
        )

    return (
        f"Eligible for '{course_title}'!\n"
        f"Branch: {student_branch} (allowed: {', '.join(branches)})\n"
        f"CGPA: {cgpa} (minimum required: {min_cgpa})\n"
        f"Backlogs: {backlogs} (maximum allowed: {max_backlogs})\n"
        "All eligibility criteria are satisfied."
    )


@tool
def create_support_ticket(student_name: str, email: str, issue: str) -> str:
    """Create a support ticket with the default status Open.

    Inserts one ticket into the database, commits the transaction, and
    returns the generated ticket ID with the submitted details. Raises
    ValueError for invalid input so no success is ever claimed unless the
    insert really commits.
    """
    if not student_name or not student_name.strip():
        raise ValueError("Student name is required.")
    if not email or not email.strip():
        raise ValueError("Email is required.")
    if not EMAIL_RE.match(email.strip()):
        raise ValueError("Please provide a valid email address.")
    if not issue or not issue.strip():
        raise ValueError("Issue description is required.")

    with get_connection() as conn:
        cursor = conn.cursor()
        try:
            cursor.execute(
                """
                INSERT INTO tickets (student_name, email, issue, status)
                VALUES (?, ?, ?, 'Open')
                """,
                (student_name.strip(), email.strip(), issue.strip()),
            )
            ticket_id = cursor.lastrowid
            conn.commit()
        except Exception:
            conn.rollback()
            raise

    return (
        f"Support ticket created.\n"
        f"Ticket ID: {ticket_id}\n"
        f"Student: {student_name.strip()}\n"
        f"Email: {email.strip()}\n"
        f"Issue: {issue.strip()}\n"
        f"Status: Open"
    )



# ---------------------------------------------------------------------------
# TOOL 4: KNOWLEDGE-BASE SEARCH (RAG retrieval)
# ---------------------------------------------------------------------------

from rag import retrieve as _rag_retrieve, is_kb_empty as _rag_is_empty


@tool
def search_knowledge_base(query: str) -> str:
    """Search the CampusIQ knowledge base for academic material.

    Use this for academic concept questions, questions about supplied course
    notes, and learning recommendations. Returns the most relevant chunks with
    source filename and page (when available). If the knowledge base is empty
    or nothing matches, say so clearly -- never invent sources or citations.
    """
    if not query or not query.strip():
        return "Please enter a topic or question to search the knowledge base."
    if _rag_is_empty():
        return (
            "The knowledge base is empty. Add .txt or .pdf documents to "
            "data/knowledge_base/ and restart the app, then try again."
        )
    results = _rag_retrieve(query.strip(), top_k=4)
    if not results:
        return (
            "I couldn't find anything relevant in the knowledge base for "
            f"'{query.strip()}'. Try rephrasing or adding more documents."
        )
    lines = [f"Knowledge base results for '{query.strip()}':"]
    for c in results:
        loc = f"{c.source}" + (f" (page {c.page})" if c.page else "")
        lines.append(
            f"- [{loc}] (relevance {c.score:.2f})\n  {c.text.strip()}"
        )
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# TOOL 5: RESOURCE RECOMMENDATION (RAG-backed)
# ---------------------------------------------------------------------------

@tool
def recommend_resources(topic: str) -> str:
    """Recommend learning resources for a topic from the knowledge base.

    Grounded in retrieved knowledge-base chunks with source citations. Use this
    when a student asks for resources, tutorials, or a learning path for a
    topic. Never invent resources -- only return what the knowledge base
    contains.
    """
    if not topic or not topic.strip():
        return "Please specify a topic for resource recommendations."
    if _rag_is_empty():
        return (
            "The knowledge base is empty. Add .txt or .pdf documents to "
            "data/knowledge_base/ and restart the app, then try again."
        )
    results = _rag_retrieve(topic.strip(), top_k=4)
    if not results:
        return (
            f"I don't have resources for '{topic.strip()}' in the knowledge "
            "base yet. Add relevant documents and try again."
        )
    lines = [f"Recommended resources for '{topic.strip()}':"]
    for c in results:
        loc = f"{c.source}" + (f" (page {c.page})" if c.page else "")
        lines.append(
            f"- [{loc}] (relevance {c.score:.2f})\n  {c.text.strip()}"
        )
    lines.append(
        "\nNext step: pick a resource above and start with the first section, "
        "then practice with a small exercise."
    )
    return "\n".join(lines)
