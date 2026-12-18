import importlib
import os
import tempfile
import unittest

# Point the app at a throwaway database so the real student.db is never
# touched by tests. Must be set before importing database (DB_PATH is read
# at import time).
tmpdir = tempfile.mkdtemp(prefix="campusiq_test_")
os.environ["CAMPUSIQ_DB_PATH"] = os.path.join(tmpdir, "student.db")

import database  # noqa: E402
importlib.reload(database)
database.initialize_database()

from tools import check_eligibility, create_support_ticket, search_courses  # noqa: E402


class TestTools(unittest.TestCase):
    def test_search_courses_found(self):
        result = search_courses.invoke({"keyword": "python"})
        self.assertIn("Python Programming", result)
        self.assertIn("6 Weeks", result)

    def test_search_courses_case_insensitive(self):
        result = search_courses.invoke({"keyword": "JAVA"})
        self.assertIn("Java Full Stack Development", result)

    def test_search_courses_description_keyword(self):
        result = search_courses.invoke({"keyword": "GenAI"})
        self.assertIn("Artificial Intelligence", result)

    def test_search_courses_literal_percent(self):
        # A user-typed % must match literally, not act as a wildcard.
        result = search_courses.invoke({"keyword": "100%"})
        self.assertEqual(result, "No matching courses found.")

    def test_search_courses_none(self):
        result = search_courses.invoke({"keyword": "zzznothing"})
        self.assertEqual(result, "No matching courses found.")

    def test_search_courses_empty_keyword(self):
        result = search_courses.invoke({"keyword": ""})
        self.assertIn("Please enter a keyword", result)

    def test_eligibility_eligible(self):
        result = check_eligibility.invoke({
            "course_name": "Python Programming",
            "branch": "cse",
            "cgpa": 8.0,
            "backlogs": 1,
        })
        self.assertIn("Eligible", result)

    def test_eligibility_branch_normalized(self):
        result = check_eligibility.invoke({
            "course_name": "Python Programming",
            "branch": "  cSe ",
            "cgpa": 7.0,
            "backlogs": 0,
        })
        self.assertIn("Eligible", result)

    def test_eligibility_exact_name_no_ambiguity(self):
        # "Python" is a substring of exactly one course -> eligible, no ambiguity prompt.
        result = check_eligibility.invoke({
            "course_name": "Python",
            "branch": "CSE",
            "cgpa": 8.0,
            "backlogs": 0,
        })
        self.assertIn("Eligible", result)

    def test_eligibility_not_found(self):
        result = check_eligibility.invoke({
            "course_name": "No Such Course",
            "branch": "CSE",
            "cgpa": 8.0,
            "backlogs": 0,
        })
        self.assertEqual(result, "Course not found.")

    def test_eligibility_branch_fail(self):
        result = check_eligibility.invoke({
            "course_name": "Java Full Stack Development",
            "branch": "EEE",
            "cgpa": 9.0,
            "backlogs": 0,
        })
        self.assertIn("Not eligible", result)

    def test_eligibility_cgpa_fail(self):
        result = check_eligibility.invoke({
            "course_name": "Artificial Intelligence",
            "branch": "CSE",
            "cgpa": 5.0,
            "backlogs": 0,
        })
        self.assertIn("Not eligible", result)

    def test_eligibility_backlogs_fail(self):
        result = check_eligibility.invoke({
            "course_name": "Data Analytics",
            "branch": "CSE",
            "cgpa": 7.0,
            "backlogs": 9,
        })
        self.assertIn("Not eligible", result)

    def test_eligibility_invalid_cgpa(self):
        result = check_eligibility.invoke({
            "course_name": "Python Programming",
            "branch": "CSE",
            "cgpa": 12.0,
            "backlogs": 0,
        })
        self.assertIn("CGPA must be between 0.0 and 10.0", result)

    def test_eligibility_cgpa_too_low(self):
        result = check_eligibility.invoke({
            "course_name": "Python Programming",
            "branch": "CSE",
            "cgpa": -1.0,
            "backlogs": 0,
        })
        self.assertIn("CGPA must be between 0.0 and 10.0", result)

    def test_eligibility_negative_backlogs(self):
        result = check_eligibility.invoke({
            "course_name": "Python Programming",
            "branch": "CSE",
            "cgpa": 8.0,
            "backlogs": -1,
        })
        self.assertIn("cannot be negative", result)

    def test_create_ticket_success(self):
        result = create_support_ticket.invoke({
            "student_name": "Ada Lovelace",
            "email": "ada@example.edu",
            "issue": "Cannot enroll in Java course.",
        })
        self.assertIn("Ticket ID:", result)
        self.assertIn("Status: Open", result)
        self.assertIn("Ada Lovelace", result)

    def test_create_ticket_validation(self):
        with self.assertRaises(ValueError):
            create_support_ticket.invoke({
                "student_name": "",
                "email": "ada@example.edu",
                "issue": "x",
            })
        with self.assertRaises(ValueError):
            create_support_ticket.invoke({
                "student_name": "Ada",
                "email": "not-an-email",
                "issue": "x",
            })
        with self.assertRaises(ValueError):
            create_support_ticket.invoke({
                "student_name": "Ada",
                "email": "ada@example.edu",
                "issue": "",
            })

    def test_ticket_status_default_open(self):
        create_support_ticket.invoke({
            "student_name": "Ada Lovelace",
            "email": "ada2@example.edu",
            "issue": "Self-contained ticket.",
        })
        with database.get_connection() as conn:
            cur = conn.cursor()
            cur.execute("SELECT status FROM tickets WHERE email = ?", ("ada2@example.edu",))
            row = cur.fetchone()
            self.assertIsNotNone(row)
            self.assertEqual(row[0], "Open")



# ---- Knowledge base (RAG) tests ----
import importlib
import shutil
import tempfile

import rag  # noqa: E402


class TestKnowledgeBase(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="campusiq_rag_test_")
        self.kb = os.path.join(self.tmp, "knowledge_base")
        self.store = os.path.join(self.tmp, "chroma_db")
        os.makedirs(self.kb, exist_ok=True)
        os.environ["CAMPUSIQ_KNOWLEDGE_BASE_DIR"] = self.kb
        os.environ["CAMPUSIQ_VECTOR_STORE_DIR"] = self.store
        importlib.reload(rag)

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)
        os.environ.pop("CAMPUSIQ_KNOWLEDGE_BASE_DIR", None)
        os.environ.pop("CAMPUSIQ_VECTOR_STORE_DIR", None)

    def _write(self, name, text):
        with open(os.path.join(self.kb, name), "w", encoding="utf-8") as f:
            f.write(text)

    def test_rag_empty_kb(self):
        self.assertTrue(rag.is_kb_empty())
        self.assertEqual(rag.retrieve("anything", top_k=3), [])
        st = rag.kb_status()
        self.assertTrue(st["empty"])
        self.assertEqual(st["total_chunks"], 0)

    def test_rag_ingest_and_retrieve(self):
        self._write("learning_resources.txt",
                    "Big O notation describes algorithm efficiency. "
                    "O(n) is linear time. Resources: python.org tutorial.")
        summary = rag.ingest_knowledge_base()
        self.assertEqual(summary["total_sources"], 1)
        self.assertGreater(summary["total_chunks"], 0)
        self.assertFalse(rag.is_kb_empty())
        results = rag.retrieve("Big O notation linear time", top_k=3)
        self.assertGreaterEqual(len(results), 1)
        self.assertEqual(results[0].source, "learning_resources.txt")
        self.assertIn("Big O", results[0].text)

    def test_rag_repeatable_ingest_no_duplicates(self):
        self._write("notes.txt", "Pass by reference versus pass by value in Python.")
        s1 = rag.ingest_knowledge_base()
        s2 = rag.ingest_knowledge_base()
        self.assertEqual(s1["total_chunks"], s2["total_chunks"])
        self.assertEqual(s2["skipped"], ["notes.txt"])

    def test_rag_recommend_resources(self):
        self._write("learning_resources.txt",
                    "Python tutorial: python.org covers variables and loops. "
                    "SQL course: learn basic queries and joins.")
        rag.ingest_knowledge_base()
        results = rag.recommend_resources("Python tutorial", top_k=3)
        self.assertGreaterEqual(len(results), 1)
        self.assertTrue(all(hasattr(c, "source") and c.source for c in results))


if __name__ == "__main__":
    unittest.main()
