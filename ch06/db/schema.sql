-- ============================================================
--  6장. 벡터 검색 기반 AI 추천 시스템 - DB 스키마
--  파일: db/schema.sql
-- ============================================================

-- pgvector 확장 활성화
CREATE EXTENSION IF NOT EXISTS vector;

-- ============================================================
--  뉴스 기사 임베딩 테이블
-- ============================================================
CREATE TABLE IF NOT EXISTS news_embeddings (
    id          SERIAL PRIMARY KEY,
    title       VARCHAR(300)  NOT NULL,
    content     TEXT          NOT NULL,
    category    VARCHAR(50),
    embedding   vector(384),                          -- MiniLM 384차원
    created_at  TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

-- ============================================================
--  상품 임베딩 테이블
-- ============================================================
CREATE TABLE IF NOT EXISTS product_embeddings (
    id          SERIAL PRIMARY KEY,
    name        VARCHAR(200)  NOT NULL,
    description TEXT,
    category    VARCHAR(100),
    price       NUMERIC(12,2),
    embedding   vector(384),
    created_at  TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

-- ============================================================
--  예측/검색 로그 테이블
-- ============================================================
CREATE TABLE IF NOT EXISTS search_log (
    id          SERIAL PRIMARY KEY,
    query_text  TEXT          NOT NULL,
    search_type VARCHAR(50),                          -- 'news' | 'product' | 'recommend'
    top_k       INT           DEFAULT 5,
    result_ids  INTEGER[],                            -- 반환된 결과 ID 배열
    latency_ms  NUMERIC(8,2),                         -- 응답 시간 (밀리초)
    created_at  TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

-- ============================================================
--  HNSW 인덱스 생성 (코사인 거리 기준 ANN 검색 최적화)
--  m=16: 그래프 최대 연결 수 (높을수록 정확, 메모리 증가)
--  ef_construction=64: 인덱스 구축 시 탐색 깊이
-- ============================================================
CREATE INDEX IF NOT EXISTS idx_news_emb
    ON news_embeddings USING hnsw (embedding vector_cosine_ops)
    WITH (m = 16, ef_construction = 64);

CREATE INDEX IF NOT EXISTS idx_product_emb
    ON product_embeddings USING hnsw (embedding vector_cosine_ops)
    WITH (m = 16, ef_construction = 64);

-- 검색 로그 시간 인덱스
CREATE INDEX IF NOT EXISTS idx_search_log_created
    ON search_log (created_at);

CREATE INDEX IF NOT EXISTS idx_search_log_type
    ON search_log (search_type);

-- ============================================================
--  유틸리티 뷰: 최근 검색 통계
-- ============================================================
CREATE OR REPLACE VIEW v_search_stats AS
SELECT
    search_type,
    COUNT(*)                          AS total_searches,
    ROUND(AVG(latency_ms), 2)         AS avg_latency_ms,
    ROUND(MIN(latency_ms), 2)         AS min_latency_ms,
    ROUND(MAX(latency_ms), 2)         AS max_latency_ms,
    MAX(created_at)                   AS last_searched_at
FROM search_log
GROUP BY search_type
ORDER BY total_searches DESC;

-- ============================================================
--  확인 쿼리 (설치 후 실행)
-- ============================================================
-- SELECT extname, extversion FROM pg_extension WHERE extname = 'vector';
-- \d news_embeddings
-- \d product_embeddings
-- SELECT schemaname, indexname, indexdef FROM pg_indexes
--   WHERE tablename IN ('news_embeddings', 'product_embeddings');
