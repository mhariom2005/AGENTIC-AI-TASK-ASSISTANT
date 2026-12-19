# Agentic AI Task Assistant

Turns natural-language requests into **structured, approvable, fully logged workflows** using a **local** Llama 3.2 (Ollama),
SQLite, ChromaDB and Streamlit. No paid API is ever contacted.

**Flow (never bypassed):** Natural Language → Understand → Plan → *Human approval* → Execute → Store → Explain.

## Quick start
```bash
python3.11 -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env
# Install Ollama (https://ollama.com/download), then:
ollama pull llama3.2:3b
ollama pull nomic-embed-text
python scripts/health_check.py     # every line should say [ok]
python run.py                      # opens the Streamlit app
```
Try it: upload `sample_data/syllabus.pdf` in the Chat sidebar and send
*"Analyze this syllabus, identify the topics, create a prioritized study plan, distribute the tasks across the next 14 days, and prepare calendar events."*

## What it does
* **Plans before acting**: a validated plan (tools, parameters, dependencies, priorities, reasons) is shown first; nothing runs until you approve.
* **Documents (RAG)**: PDFs are chunked, embedded locally and searched semantically; retrieved text is treated as untrusted data.
* **Study plans**: the model extracts topics and priorities; *code* spreads them over N days (date maths is not left to a 3B model).
* **Tasks and calendar**: local task manager and calendar with linked events and `.ics` export.
* **Audit trail**: every tool call is logged (success / failed / skipped) and explained.

## Safety guarantees (tested)
Only registered tools can appear in a plan · execution requires approval and can happen at most once (atomic DB compare-and-set) ·
a failed step is never reported as success and its dependents are skipped · document text cannot break out of its `<untrusted_document>` fence ·
upload names are sanitised and read tools block path traversal · duplicate PDFs are not re-embedded · ingestion rolls back completely on failure.

## Tests
```bash
pytest -q                      # no Ollama needed (fake LLM/embedder)
pytest -m integration -s       # real model acceptance test (skips if Ollama is down)
python evaluation/run_evaluation.py   # real-model evaluation -> evaluation/results/
```
The fake-model tests prove wiring and safety, **not** how well the 3B model plans. See `docs/TESTING.md` and `docs/EVALUATION.md`.

## Layout
`core/` config, schemas, LLM, planner, study plan, agent · `database/` schema + repositories · `services/` business logic ·
`tools/` agent tools · `rag/` ingestion, embeddings, vector store, retriever · `app/` Streamlit UI · `evaluation/` · `docs/` · `scripts/` · `tests/`

## Docs
`docs/ARCHITECTURE.md` · `DATABASE_DESIGN.md` · `API_REFERENCE.md` · `USER_GUIDE.md` · `TESTING.md` · `EVALUATION.md` · `MAINTENANCE.md` · `HANDOFF.md` (status)

## Limitations
No OCR (scanned PDFs are rejected with a clear message) · naive local times, no time zones · quality on free-form requests depends on a 3B local model ·
single-user, local-only · Cancel is checked between steps only.

## Future work
OCR, time zones, external calendar sync (opt-in), multi-user auth, richer tool set, larger local models.

## Troubleshooting
* `Cannot reach Ollama` → run `ollama serve`; check `OLLAMA_BASE_URL`.
* `Model ... not installed` → `ollama pull <model>`.
* Switched embedding model → re-ingest documents (see `docs/MAINTENANCE.md`).
