# HANDOFF — instructions for the AI/engineer completing this project

Project: **Agentic AI Task Assistant** (Final Year Project). Source spec: the original master prompt (14 phases,
acceptance scenario in section 15) + the PPTX (team: Hari Om Mishra, Anushka Dixit, Anushka Singh, Ayushi Singh).
Core flow that must never change: **Natural Language → Understand → Plan → Approve → Execute → Store → Explain**.

## 0. Honest status (updated after the completion pass)
| Area | State | Verified how |
|---|---|---|
| config, exceptions, database, ingestion | done | unit tests executed |
| schemas, llm client, planner, services, tools, execution | done | tests executed (the previously "never run" tests all passed unchanged; no test was weakened) |
| `rag/embeddings`, `vector_store`, `retriever`, `services/document_service`, `tools/retrieval_tool` | done | executed tests: fake HTTP session for Ollama, real in-memory Chroma with a deterministic bag-of-words embedder |
| `core/study_plan.py`, `core/agent.py` (`AgentService`, `build_container`) | done | executed tests incl. the full acceptance flow with a FakeLLM |
| Streamlit UI (`app/`), `run.py` | done | headless `AppTest`: all 7 tabs render, Approve runs a plan once and the button disappears. **Not** looked at in a real browser |
| `evaluation/` runner + scenarios, `sample_data/syllabus.pdf`, docs | done | harness logic tested with fakes; **no real evaluation numbers exist** |
| **Live Ollama / Llama 3.2 3B run** | **NOT DONE** | the build sandbox has no Ollama. `tests/test_integration_llm.py` and `evaluation/run_evaluation.py` are ready but have never been run against a real model |

Run `pytest -q` for current counts (82 passed, 1 skipped = the Ollama integration test, at the time of writing).

## 2. What is still open (do in this order)
1. Install Ollama, pull `llama3.2:3b` and `nomic-embed-text`, run `python scripts/health_check.py`.
2. `pytest -m integration -s` (spec section 15 acceptance scenario against the real model). Fix real-model issues, most likely prompt wording
   in `prompts/planner_prompt.txt` / `prompts/document_prompt.txt` for non-study requests, which depend entirely on the 3B model.
3. `python evaluation/run_evaluation.py`; attach the generated CSV/MD; fill the manual-vs-AI table in `docs/EVALUATION.md` by hand.
4. Click through the UI in a browser once (layout/UX was only tested headlessly).
5. README problem statement/objectives/FR-NFR were drafted from the code, not from the team PPTX: align the wording with the PPTX.
6. Known limitations / future work: no OCR; naive local times (no time zones); study-plan shortcut is keyword-triggered
   (`core.study_plan.is_study_plan_request`) so unusual phrasings fall back to the general planner; Cancel during a run is only
   checked between steps and the UI does not yet expose a cancel button.

## 1. Architecture rules already established (keep them)
* Layers: UI → agent facade → planner/executor → tools → services → repositories → SQLite/Chroma. No SQL outside `database/repositories.py`; no LLM calls outside `core/llm.py`.
* Tools are the only way to act. Register in a `ToolRegistry`; a plan may reference only registered tools.
* Plan params may contain `"$<step_id>.<field>"` references; `ExecutionService` resolves them. Outputs: `create_task→task_id`, `create_calendar_event→event_id`.
* `ExecutionService.execute` requires status `approved`; approval is a DB compare-and-set. Don't bypass.
* Retrieved document text is untrusted: always inside `<untrusted_document>`; never put it in the system prompt.
* Local only: Ollama `llama3.2:3b`, `nomic-embed-text`. No silent fallback to any paid API.

## 2. Remaining work (do in this order)

### 2.1 `rag/embeddings.py`
`OllamaEmbedder(settings, session=None)`: `embed(texts: list[str]) -> list[list[float]]` using `POST {base}/api/embed`
(`{"model": settings.embedding_model, "input": [...]}` → `{"embeddings": [...]}`); batch ≤ 32; reuse the retry/timeout/error
mapping style from `core/llm.py` (raise `LLMConnectionError`, `ModelNotAvailableError` with `ollama pull nomic-embed-text`).
Validate every vector is non-empty and same length. Tests with a fake session.

### 2.2 `rag/vector_store.py`
Wrap `chromadb.PersistentClient(path=settings.chroma_dir)`, one collection `documents` (cosine). API:
`add_chunks(doc_id, filename, chunks, embeddings)` (ids `f"{doc_id}:{chunk_index}"`, metadata `doc_id, filename, page, chunk_index`),
`query(embedding, k, doc_ids=None) -> list[RetrievedChunk]` (text, score, filename, page, doc_id), `delete_document(doc_id)`,
`count(doc_id=None)`. Tests use `chromadb.EphemeralClient()` + deterministic fake embeddings (e.g. hash-based bag-of-words) — verifies *real* semantic-ish retrieval without Ollama.

### 2.3 `rag/retriever.py`
`Retriever(embedder, store, settings)`: `retrieve(query, k=None, doc_ids=None) -> list[RetrievedChunk]` and
`format_context(chunks, max_chars=6000) -> str` producing `[source: file.pdf p.3]\n text` blocks (this string feeds `Planner.plan(retrieved_context=...)`).

### 2.4 `services/document_service.py`
`DocumentService(doc_repo, embedder, store, settings)`:
`ingest(path_or_bytes, filename) -> doc dict` — copy file into `documents_dir` (sanitise name with `Path(name).name`),
`sha256_file` → if `doc_repo.get_by_hash` exists raise `DuplicateDocumentError` (no re-embedding), `extract_pdf_pages` → `chunk_pages` → embed → `store.add_chunks` → `doc_repo.add(..., chunk_count)`.
If embedding/vector step fails: roll back (delete stored chunks + file + DB row) and re-raise. `remove(doc_id)` deletes Chroma chunks, DB row, file. `list()`.
Tests: duplicate upload, corrupt PDF, remove, rollback on embedder failure.

### 2.5 `tools/retrieval_tool.py`
`search_documents(query: str, top_k: int=5, filename: Optional[str])` → output `{"chunks":[{text,filename,page,score}], "context": formatted}`; summary lists source refs. Register alongside other tools.

### 2.6 `core/agent.py` — orchestration facade (this is what the UI calls)
```
class AgentService:
    __init__(settings, llm, planner, retriever, document_service, execution_service, task_service, calendar_service, conversations)
    handle_message(conversation_id, text, uploaded_doc_ids=None) -> ExecutionPlan
        # 1 store user msg  2 retrieve context (if docs exist: retriever.retrieve(text)) 3 planner.plan(...)
        # 4 execution_service.submit_plan  5 store assistant msg with plan_id  (NEVER executes)
    approve_and_execute(plan_id, cancel_check=None) -> ExecutionReport   # approve() then execute()
    reject(plan_id); explain(plan_id) -> str (rationale + per-step tool rationale + logs)
def build_container(settings) -> AppContainer   # wires everything, registers ALL tools, runs migrate(); used by UI + scripts
```
Also handle: clarification plans (show questions, store them as assistant message), model-unavailable errors (surface
install help), and the **study-plan acceptance flow**: the planner prompt must yield ≥1 `search_documents`/`read_document` step then
per-topic `create_task` + `create_calendar_event` steps spread over 14 days. Because a 3B model plans poorly when it must *read*
the PDF first, implement a **two-phase plan**: phase A = retrieve context in code *before* planning (step 2 above) so the planner sees the syllabus text
and emits only create_task/create_calendar_event steps. Add a prompt `prompts/document_prompt.txt` (extract topics+priorities from context as JSON) and
optionally a `core/study_plan.py` helper that asks the LLM for `{topics:[{name,priority,est_hours}]}` then deterministically spreads topics over N days
(round-robin by priority, one 1-hour event/day at a configurable time) — deterministic date math is more reliable than LLM date math. Feed the result to the plan as steps.
Tests: FakeLLM (see `tests/conftest.py`) for `test_agent.py` additions: message→plan never executes; approve→executes; reject→no tasks.

### 2.7 Streamlit UI (`app/main.py`, `app/pages/`, `app/components/`)
Use `@st.cache_resource` for `build_container`. Pages/tabs: **Chat** (history from `messages`, `st.chat_input`, sidebar PDF uploader
calling `DocumentService.ingest`, plan preview card showing intent, rationale, each step: tool + params + depends_on + priority + rationale, with
**Approve & Run / Reject** buttons, progress via `cancel_check` + `st.status`, final report); **Tasks** (dataframe, filters/sort/search, edit/complete/delete);
**Calendar** (upcoming list, create/edit/delete, ICS download via `st.download_button`); **Documents** (list, chunk counts, remove);
**Execution History** (plans + `tool_executions` table, failed rows highlighted, error details); **Feedback** (1–5 stars → `FeedbackRepository`);
**System** (health: Ollama/model checks with install commands). Show `st.error` for every `AppError`; never show tracebacks or env values. Disable Approve if plan status ≠ awaiting_approval (prevents double-click re-execution).
Add `run.py` (`subprocess.run([sys.executable,"-m","streamlit","run","app/main.py"])` after config validation).

### 2.8 Evaluation framework (`evaluation/` or `scripts/evaluate.py`)
Create 10–20 scenarios in `evaluation/scenarios.json` (request, fixture PDF if any, expected tool set, expected counts, expected priority rules). Must include
"Read my syllabus PDF and create a study plan with calendar entries." Runner executes each against the **real** local Llama with auto-approval, in a temp DB, and records:
success (all expected tools succeeded + expected artefacts exist), step count, wall time, tool success rate (`ToolLogRepository.stats`), planning accuracy
(expected-vs-actual tool sequence), retrieval relevance (keyword hit-rate of top-k for labelled queries), user rating (from `feedback`). Output CSV + Markdown into `evaluation/results/`.
Include a manual-vs-AI table template with columns the *team measures by hand* (leave blank cells; **never fabricate numbers**). Document in `docs/EVALUATION.md`.
Add `sample_data/syllabus.pdf` (generate with reportlab; ~2 pages, 8–10 topics with weights) for demos/tests.

### 2.9 Remaining files from the spec
`docs/DATABASE_DESIGN.md` (ER diagram in Mermaid from `001_initial.sql`; migration procedure: add `002_*.sql`, never edit applied files),
`docs/API_REFERENCE.md` (public classes/methods), `docs/USER_GUIDE.md`, `docs/MAINTENANCE.md`, `docs/TESTING.md` (incl. integration procedure),
`README.md` additions (problem statement, objectives, scope, FR/NFR, tech justification, limitations, future work — pull from the PPTX wording),
`tests/test_integration_llm.py` marked `@pytest.mark.integration` (skips if Ollama down) that runs the acceptance scenario for real.
A per-file documentation table (responsibility, classes, deps, I/O, integration, tests) belongs in `docs/API_REFERENCE.md`.

### 2.10 Final acceptance (spec §15)
With Ollama running and models pulled, upload `sample_data/syllabus.pdf` and send:
*"Analyze this syllabus, identify the topics, create a prioritized study plan, distribute the tasks across the next 14 days, and prepare calendar events."*
Verify: plan displayed with steps → approve → tasks + linked events persisted → execution report + `tool_executions` rows. Record what was and wasn't verified.

## 3. Known design decisions / gotchas
* `core/llm.py` uses raw Ollama REST (not LangChain) for exact timeout/retry/JSON control. If the team wants LangChain "where it adds value", use it for the
  embedding wrapper/text splitter or `ChatOllama` behind the same `generate_structured` interface — don't let it execute tools autonomously.
* Task `deadline` is a date; event times are naive local datetimes (ICS "floating"). Timezone support = future work.
* Duplicate task/event creation raises → the step is `failed` (visible), by design.
* llama3.2:3b often emits invalid dates/JSON; the planner retries (`LLM_MAX_RETRIES`) and re-plans once with the rejection reason. Prefer deterministic code for date distribution (see 2.6).
* DB: WAL mode, FK enforcement on, `BEGIN IMMEDIATE` transactions; `:memory:` supported for tests.
* Do not commit `.env`, `data/*.db`, uploaded PDFs.
