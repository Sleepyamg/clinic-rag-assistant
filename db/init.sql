-- Runs once, the first time the Postgres volume is created.
CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS documents (
    id            UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    filename      TEXT NOT NULL,
    title         TEXT,
    content_hash  TEXT NOT NULL UNIQUE,          -- sha256 of the file: re-uploading the same file is a no-op
    num_chunks    INT  NOT NULL DEFAULT 0,
    created_at    TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS chunks (
    id            BIGSERIAL PRIMARY KEY,
    document_id   UUID NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    chunk_index   INT  NOT NULL,
    page          INT,                           -- PDF page (NULL for md/txt/docx)
    section       TEXT,                          -- nearest heading
    content       TEXT NOT NULL,                 -- text shown to the user / sent to the LLM
    search_text   TEXT NOT NULL,                 -- title + heading + content, normalized (Arabic letters unified, lowercase)
    embedding     vector(1024) NOT NULL,         -- bge-m3 dense vectors are 1024-dim
    -- 'simple' config = no stemming, works for both Arabic and English
    tsv           tsvector GENERATED ALWAYS AS (to_tsvector('simple', search_text)) STORED
);

-- Approximate nearest-neighbour index for vector search (cosine distance)
CREATE INDEX IF NOT EXISTS chunks_embedding_hnsw ON chunks USING hnsw (embedding vector_cosine_ops);
-- Full-text index for keyword search (the "hybrid" half)
CREATE INDEX IF NOT EXISTS chunks_tsv_gin ON chunks USING gin (tsv);
CREATE INDEX IF NOT EXISTS chunks_document_id ON chunks (document_id);

-- Every question/answer is logged: useful for debugging, feedback and building eval sets.
CREATE TABLE IF NOT EXISTS queries (
    id                 UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    question           TEXT NOT NULL,
    answer             TEXT,
    sources            JSONB,
    answered           BOOLEAN,                  -- false = no chunk passed the rerank threshold
    latency_ms         INT,
    prompt_tokens      INT,
    completion_tokens  INT,
    vote               SMALLINT,                 -- 1 = thumbs up, -1 = thumbs down
    created_at         TIMESTAMPTZ NOT NULL DEFAULT now()
);
