# CampusIQ — Your Intelligent Student Assistant

A Streamlit chat app that helps students search courses, check eligibility,
create support tickets, and ask academic questions backed by a knowledge base.
Built with LangChain tool-calling agents and Groq.

## Project structure

```
campus ai agent/
  app.py              # Streamlit UI: chat, sidebar, Clear Chat, session state
  agent.py            # LangChain Groq agent with intent routing (RAG + tools)
  database.py         # SQLite schema, connections, seeding
  tools.py            # search_courses, check_eligibility, create_support_ticket,
                      search_knowledge_base, recommend_resources
  rag.py              # knowledge-base ingestion + TF-IDF retrieval (data/chroma_db/)
  student.db          # local SQLite DB (seeded with 4 starter courses)
  requirements.txt    # pinned runtime dependencies
  .env.example        # copy to .env and add your GROQ_API_KEY
  .streamlit/secrets.toml.example
  tests/test_tools.py # tests that run without a Groq API key
  data/knowledge_base/# put .txt / .pdf academic documents here (see README in folder)
  data/chroma_db/     # vector store, rebuilt on every startup (not committed)
```

## Prerequisites

- Python 3.10–3.14 (developed and tested on Python 3.14; Streamlit Community
  Cloud supports the same range — develop in the same version you deploy).
- A Groq API key (get one at https://console.groq.com).

## Run in VS Code (local development)

1. Open the folder `campus ai agent` in VS Code.
2. Create and activate a virtual environment:

   ```powershell
   python -m venv .venv
   .venv\Scripts\Activate.ps1
   ```

3. Install dependencies:

   ```powershell
   .\.venv\Scripts\python -m pip install -r requirements.txt
   ```

4. Configure the Groq key:

   ```powershell
   copy .env.example .env
   # edit .env and paste your own GROQ_API_KEY
   ```

   The local `.env` already exists with `GROQ_MODEL=openai/gpt-oss-120b`. Add
   your `GROQ_API_KEY` there. Never commit `.env` — it is gitignored. Never
   paste your key into chat.

5. Run the app:

   ```powershell
   .\.venv\Scripts\streamlit run app.py
   ```

   The app opens at http://localhost:8501.

## Configuration

| Variable | Required | Example | Notes |
|---|---|---|---|
| `GROQ_API_KEY` | Yes | `gsk_...` | Groq API key. Locally in `.env`; on Streamlit Cloud in App settings > Secrets. |
| `GROQ_MODEL` | No | `openai/gpt-oss-120b` | Default model. Set in `.env`, `.env.example`, and the Streamlit secrets example. |

Missing `GROQ_API_KEY` fails startup with a clear error message instead of a crash.

## Services

1. **Course search** — type a course name or keyword (e.g. "python", "AI") and
   see course ID, name, description, duration and minimum CGPA.
2. **Eligibility check** — give a course name, your branch, CGPA and backlog
   count; CampusIQ looks up the course criteria in the database and tells you
   eligible or not, with the criteria that decided it.
3. **Support ticket** — only created when you explicitly ask for one. CampusIQ
   collects your name, email and issue first, then inserts the ticket with
   status `Open` and returns the ticket ID.
4. **Academic Q&A & recommendations (RAG)** — ask about concepts in your
   supplied notes or request learning-resource recommendations. CampusIQ
   retrieves from the knowledge base and answers with source citations.

## Agent routing

The LangChain Groq agent selects a workflow by intent:

| Intent | Workflow | Tool |
|---|---|---|
| Academic concept / notes question | RAG (grounded, cited) | `search_knowledge_base` |
| Learning-resource recommendation | RAG (grounded, cited) | `recommend_resources` |
| Course catalog lookup | database tool | `search_courses` |
| Eligibility check | database tool (decision only) | `check_eligibility` |
| Support ticket | database tool (explicit consent) | `create_support_ticket` |

Mixed questions run each relevant workflow and combine the results, labeling
knowledge-base sources and database/action results clearly.

## Knowledge base (RAG)

- **Ingested file types:** `.txt` and `.pdf` placed in `data/knowledge_base/`.
  Example inputs: `learning_resources.txt` and `academic_notes.pdf`. These are
  **not supplied** — create them yourself. CampusIQ never fabricates academic
  documents.
- **Chunking:** overlapping chunks (600 chars, 100-char overlap) via
  `RecursiveCharacterTextSplitter`, preserving source filename and page (PDFs).
- **Embeddings:** scikit-learn `TfidfVectorizer` (word-level 1–2-grams). Pure
  Python, no API key, no model download — works on Streamlit Community Cloud
  without build tools. Documented as the embedding provider and configurable
  via `EMBEDDING_PROVIDER` / `EMBEDDING_MODEL` in `rag.py`.
- **Vector store:** persisted to `data/chroma_db/` (configurable via
  `CAMPUSIQ_VECTOR_STORE_DIR`). Rebuilt on every startup from current source
  files, so added/changed/deleted documents are reflected exactly once — no
  duplicate or stale chunks. A real `chromadb` store can be swapped in later
  (it installs cleanly on Streamlit Cloud's Linux).
- **Citations:** retrieved chunks include source filename and page (when
  available). CampusIQ never invents sources or citations.
- **Empty knowledge base:** if no documents are present, CampusIQ says the
  knowledge base is empty and explains how to add documents, rather than making
  things up.
- **Refresh:** drop new/updated files into `data/knowledge_base/` and restart
  the app; ingestion runs automatically.

## Deploy to Streamlit Community Cloud

1. Push this folder to a public GitHub repository (do not commit `.env`,
   `student.db` ticket data, or `data/chroma_db/` — all gitignored).
2. Go to https://streamlit.io/cloud, sign in with GitHub, create a new app:
   - Repository: your CampusIQ repo
   - Branch: `main`
   - Main file path: `app.py`
   - Python version: 3.14 (match local development)
3. In App settings > Secrets, add:

   ```toml
   GROQ_API_KEY = "your_groq_api_key"
   GROQ_MODEL = "openai/gpt-oss-120b"
   ```

4. Click Deploy. The app installs `requirements.txt` and starts.

Deployment is complete only once Streamlit Cloud reports the app live and you
can open the provided URL. The local `.env` key is **not** deployed automatically
— add it separately in Cloud Secrets.

## SQLite persistence on Streamlit Cloud

Streamlit Community Cloud's local filesystem is not guaranteed to survive
restarts and redeploys. Tickets stored in the local `student.db` are therefore
**demo data, not durable production records**. If durable tickets are required,
point `CAMPUSIQ_DB_PATH` at a persistent database (or replace SQLite with a
managed database such as PostgreSQL/Supabase/Neon) once credentials are
available. Until then, the app remains deployable as a demo with this
limitation clearly documented.

## Tests

Run without a Groq API key (uses a temporary copy of the database and a
temporary knowledge base):

```powershell
\.venv\Scripts\python -m unittest discover -s tests -v
```

23 tests cover course search, eligibility (exact/ambiguous/not-found, input
validation), ticket creation/validation, knowledge-base empty/ingest/retrieve
with citations, repeatable ingestion without duplicates, and resource
recommendations.

## Safety

The agent never invents courses, criteria, ticket IDs, sources or citations;
eligibility is decided only from database data. Failures show a user-safe
message — raw stack traces and secrets are never shown in the interface.
