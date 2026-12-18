# CampusIQ Knowledge Base

Place your academic source documents here so CampusIQ can answer questions
from them and recommend learning resources.

Supported file types: ``.txt`` and ``.pdf``

Example inputs (create these yourself -- do not fabricate content):

- ``learning_resources.txt`` -- links/notes for learning resources (tutorials,
  documentation, practice problems, videos).
- ``academic_notes.pdf`` -- your course notes, lecture slides, or readings.

How it works
------------
1. Add one or more supported documents to this folder.
2. Run CampusIQ and ask an academic question (e.g. "What is Big O notation?").
   CampusIQ re-ingests the folder on startup, embeds the chunks, and answers
   with source citations.
3. Ask for recommendations (e.g. "Recommend resources for learning Python") and
   CampusIQ returns relevant chunks with citations.

Refresh the index
-----------------
The knowledge base is re-ingested automatically on every app startup, so you
only need to drop new/updated files into this folder and restart the app.

Important
---------
CampusIQ never invents sources or citations. If the knowledge base is empty or
does not contain enough evidence for your question, it will say so rather than
making something up.
