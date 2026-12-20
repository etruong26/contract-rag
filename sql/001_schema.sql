-- 001_schema.sql: tables and indexes.
-- Runs automatically the first time the Docker database starts.

create extension if not exists vector;

-- One row per contract. RAG doesn't need this table; the agent's SQL tool does.
create table if not exists contracts (
  id              text primary key,         -- CUAD title, e.g. LIMEENERGYCO_09_09_1999-EX-10-DISTRIBUTOR AGREEMENT
  title           text not null,
  agreement_type  text,                     -- taken from the title: "distributor agreement"
  char_count      int,
  -- Filled in by Phase 5 (LLM extraction). Text, not date: contracts write dates many ways.
  parties         text[],
  agreement_date  text,
  expiration_date text,
  governing_law   text,
  clauses         jsonb not null default '{}',  -- {"non_compete": true, "exclusivity": false, ...}
  extracted_by    text                          -- which model + prompt version filled this row
);

-- One row per chunk. config_tag lets several chunking experiments live side by side.
create table if not exists chunks (
  id           bigint generated always as identity primary key,
  contract_id  text not null references contracts(id) on delete cascade,
  config_tag   text not null,
  chunk_index  int  not null,
  char_start   int  not null,               -- where the chunk starts in the contract text
  char_end     int  not null,               -- used to match chunks to the spans lawyers marked
  section      text,                        -- nearest heading above the chunk, used in citations
  content      text not null,
  embedding    vector(384),                 -- bge-small-en-v1.5 produces 384 numbers per chunk
  fts          tsvector generated always as (to_tsvector('english', content)) stored
);

-- HNSW: the approximate-nearest-neighbor graph for fast vector search (cosine distance).
create index if not exists chunks_embedding_hnsw on chunks
  using hnsw (embedding vector_cosine_ops) with (m = 16, ef_construction = 64);
-- GIN: the inverted index behind keyword search.
create index if not exists chunks_fts_gin on chunks using gin (fts);
create index if not exists chunks_cfg_contract on chunks (config_tag, contract_id);