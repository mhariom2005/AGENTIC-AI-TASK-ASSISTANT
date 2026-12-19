-- 001_initial.sql : base schema. Applied once by database.connection.Database.migrate()
CREATE TABLE documents (
    id            TEXT PRIMARY KEY,
    filename      TEXT NOT NULL,
    file_hash     TEXT NOT NULL UNIQUE,         -- SHA-256, prevents duplicate ingestion
    stored_path   TEXT,
    page_count    INTEGER NOT NULL DEFAULT 0,
    chunk_count   INTEGER NOT NULL DEFAULT 0,
    status        TEXT NOT NULL DEFAULT 'ingested' CHECK (status IN ('ingested','failed','removed')),
    error         TEXT,
    uploaded_at   TEXT NOT NULL
);

CREATE TABLE conversations (
    id          TEXT PRIMARY KEY,
    title       TEXT NOT NULL DEFAULT 'New conversation',
    created_at  TEXT NOT NULL
);

CREATE TABLE messages (
    id               INTEGER PRIMARY KEY AUTOINCREMENT,
    conversation_id  TEXT NOT NULL REFERENCES conversations(id) ON DELETE CASCADE,
    role             TEXT NOT NULL CHECK (role IN ('user','assistant','system')),
    content          TEXT NOT NULL,
    plan_id          TEXT,
    created_at       TEXT NOT NULL
);
CREATE INDEX idx_messages_conv ON messages(conversation_id, id);

CREATE TABLE execution_plans (
    plan_id          TEXT PRIMARY KEY,
    conversation_id  TEXT REFERENCES conversations(id) ON DELETE SET NULL,
    user_request     TEXT NOT NULL,
    intent           TEXT NOT NULL,
    rationale        TEXT NOT NULL DEFAULT '',
    status           TEXT NOT NULL CHECK (status IN
        ('needs_clarification','awaiting_approval','approved','rejected',
         'executing','completed','partial','failed','cancelled')),
    approval_status  TEXT NOT NULL DEFAULT 'pending' CHECK (approval_status IN ('pending','approved','rejected')),
    clarification_questions TEXT NOT NULL DEFAULT '[]',   -- JSON array
    summary          TEXT,
    created_at       TEXT NOT NULL,
    updated_at       TEXT NOT NULL,
    approved_at      TEXT,
    executed_at      TEXT
);
CREATE INDEX idx_plans_status ON execution_plans(status);

CREATE TABLE execution_steps (
    plan_id          TEXT NOT NULL REFERENCES execution_plans(plan_id) ON DELETE CASCADE,
    step_id          TEXT NOT NULL,
    position         INTEGER NOT NULL,
    description      TEXT NOT NULL,
    tool             TEXT NOT NULL,
    parameters       TEXT NOT NULL DEFAULT '{}',          -- JSON object
    depends_on       TEXT NOT NULL DEFAULT '[]',          -- JSON array of step_ids
    priority         TEXT NOT NULL DEFAULT 'medium' CHECK (priority IN ('low','medium','high','urgent')),
    expected_output  TEXT NOT NULL DEFAULT '',
    rationale        TEXT NOT NULL DEFAULT '',
    status           TEXT NOT NULL DEFAULT 'pending' CHECK (status IN ('pending','running','success','failed','skipped')),
    PRIMARY KEY (plan_id, step_id)
);

CREATE TABLE tasks (
    id                  TEXT PRIMARY KEY,
    title               TEXT NOT NULL CHECK (length(trim(title)) > 0),
    description         TEXT NOT NULL DEFAULT '',
    priority            TEXT NOT NULL DEFAULT 'medium' CHECK (priority IN ('low','medium','high','urgent')),
    status              TEXT NOT NULL DEFAULT 'pending' CHECK (status IN ('pending','in_progress','completed','cancelled')),
    deadline            TEXT,                                   -- ISO date YYYY-MM-DD
    source_document_id  TEXT REFERENCES documents(id) ON DELETE SET NULL,
    plan_id             TEXT REFERENCES execution_plans(plan_id) ON DELETE SET NULL,
    created_at          TEXT NOT NULL,
    updated_at          TEXT NOT NULL,
    completed_at        TEXT
);
CREATE INDEX idx_tasks_status   ON tasks(status);
CREATE INDEX idx_tasks_deadline ON tasks(deadline);
CREATE INDEX idx_tasks_title    ON tasks(title COLLATE NOCASE);

CREATE TABLE calendar_events (
    id           TEXT PRIMARY KEY,
    title        TEXT NOT NULL CHECK (length(trim(title)) > 0),
    description  TEXT NOT NULL DEFAULT '',
    start_time   TEXT NOT NULL,                                -- ISO datetime
    end_time     TEXT NOT NULL,
    location     TEXT NOT NULL DEFAULT '',
    task_id      TEXT REFERENCES tasks(id) ON DELETE SET NULL,
    plan_id      TEXT REFERENCES execution_plans(plan_id) ON DELETE SET NULL,
    created_at   TEXT NOT NULL,
    updated_at   TEXT NOT NULL,
    CHECK (end_time > start_time)
);
CREATE INDEX idx_events_start ON calendar_events(start_time);
CREATE INDEX idx_events_task  ON calendar_events(task_id);

CREATE TABLE tool_executions (
    execution_id    TEXT PRIMARY KEY,
    plan_id         TEXT REFERENCES execution_plans(plan_id) ON DELETE SET NULL,
    step_id         TEXT,
    tool_name       TEXT NOT NULL,
    input_json      TEXT NOT NULL DEFAULT '{}',
    status          TEXT NOT NULL CHECK (status IN ('running','success','failed','skipped')),
    started_at      TEXT NOT NULL,
    ended_at        TEXT,
    duration_ms     INTEGER,
    output_summary  TEXT,
    error           TEXT
);
CREATE INDEX idx_toolexec_plan ON tool_executions(plan_id);

CREATE TABLE feedback (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    plan_id     TEXT NOT NULL REFERENCES execution_plans(plan_id) ON DELETE CASCADE,
    rating      INTEGER NOT NULL CHECK (rating BETWEEN 1 AND 5),
    comment     TEXT NOT NULL DEFAULT '',
    created_at  TEXT NOT NULL
);
