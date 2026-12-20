-- 002_hybrid_search.sql: keyword + semantic search fused with Reciprocal Rank Fusion (RRF).
--
-- How it works:
--   kw  = top candidates by keyword relevance (Postgres full-text ranking)
--   sem = top candidates by cosine distance to the query embedding (HNSW index)
--   Each chunk scores  weight / (rrf_k + rank)  from each list it appears in; scores add up.
--   Only ranks matter, never raw scores, so we never compare a keyword score to a cosine distance.
--
-- semantic_weight = 0 gives pure keyword search; keyword_weight = 0 gives pure semantic search.

create or replace function hybrid_search(
  query_text       text,
  query_embedding  vector(384),
  match_count      int   default 10,
  candidate_count  int   default 40,
  keyword_weight   float default 0.3,
  semantic_weight  float default 0.7,
  rrf_k            int   default 60,
  p_config_tag     text  default 'baseline',
  p_contract_id    text  default null       -- optional: search inside one contract only
)
returns table (
  chunk_id bigint, contract_id text, section text, content text,
  char_start int, char_end int,
  keyword_rank bigint, semantic_rank bigint, score float
)
language sql stable
as $$
with kw as (
  -- plainto_tsquery ANDs every word ('cap' & 'liabil' & ...), so long questions match almost
  -- nothing. We swap & for | to OR the words; ts_rank_cd still ranks chunks with more of them higher.
  select c.id,
         row_number() over (order by ts_rank_cd(c.fts, q) desc) as r
  from chunks c,
       cast(replace(plainto_tsquery('english', query_text)::text, '&', '|') as tsquery) q
  where keyword_weight > 0
    and c.config_tag = p_config_tag
    and (p_contract_id is null or c.contract_id = p_contract_id)
    and c.fts @@ q
  order by r
  limit candidate_count
),
sem as (
  select id, row_number() over (order by dist) as r
  from (
    select c.id, c.embedding <=> query_embedding as dist
    from chunks c
    where semantic_weight > 0
      and c.config_tag = p_config_tag
      and (p_contract_id is null or c.contract_id = p_contract_id)
    order by c.embedding <=> query_embedding     -- plain ORDER BY lets Postgres use the HNSW index
    limit candidate_count
  ) nearest
)
select c.id, c.contract_id, c.section, c.content, c.char_start, c.char_end,
       kw.r, sem.r,
       coalesce(keyword_weight  / (rrf_k + kw.r),  0.0)
     + coalesce(semantic_weight / (rrf_k + sem.r), 0.0) as score
from kw
full outer join sem on kw.id = sem.id
join chunks c on c.id = coalesce(kw.id, sem.id)
order by score desc
limit match_count;
$$;