-- ====================================================
-- 그래프 추천 시스템 스키마
-- ====================================================

-- 1. 사용자 테이블
CREATE TABLE IF NOT EXISTS users (
    user_id     SERIAL PRIMARY KEY,
    username    VARCHAR(100) NOT NULL UNIQUE,
    age         SMALLINT,
    gender      CHAR(1),
    created_at  TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

-- 2. 상품(아이템) 테이블
CREATE TABLE IF NOT EXISTS items (
    item_id     SERIAL PRIMARY KEY,
    title       VARCHAR(300) NOT NULL,
    category    VARCHAR(100),
    release_year SMALLINT,
    created_at  TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

-- 3. 상호작용 엣지 테이블 (그래프의 엣지)
CREATE TABLE IF NOT EXISTS interactions (
    id          SERIAL PRIMARY KEY,
    user_id     INT REFERENCES users(user_id)  ON DELETE CASCADE,
    item_id     INT REFERENCES items(item_id)  ON DELETE CASCADE,
    rating      NUMERIC(3,1),             -- 평점 (선택)
    action_type VARCHAR(50) DEFAULT 'view',-- view/click/purchase/rate
    created_at  TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    UNIQUE(user_id, item_id, action_type) -- 중복 방지
);

-- 4. 노드 임베딩 저장 테이블
CREATE TABLE IF NOT EXISTS node_embeddings (
    id          SERIAL PRIMARY KEY,
    node_id     VARCHAR(50)  NOT NULL,    -- 'u_1', 'i_101' 형식
    node_type   VARCHAR(20)  NOT NULL,    -- 'user' 또는 'item'
    model_ver   VARCHAR(50)  NOT NULL,    -- 임베딩 모델 버전
    embedding   FLOAT[]      NOT NULL,    -- 임베딩 벡터 (배열)
    created_at  TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    UNIQUE(node_id, model_ver)
);

-- 5. 추천 결과 캐시 테이블
CREATE TABLE IF NOT EXISTS recommendation_cache (
    user_id         INT REFERENCES users(user_id),
    recommended_items JSONB NOT NULL,    -- [{item_id, score}, ...]
    model_ver       VARCHAR(50),
    expires_at      TIMESTAMP,
    created_at      TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    PRIMARY KEY (user_id, model_ver)
);

-- 6. 인덱스 생성 (쿼리 성능 최적화)
CREATE INDEX idx_interactions_user  ON interactions(user_id);
CREATE INDEX idx_interactions_item  ON interactions(item_id);
CREATE INDEX idx_interactions_time  ON interactions(created_at DESC);
CREATE INDEX idx_embeddings_node    ON node_embeddings(node_id, model_ver);
CREATE INDEX idx_rec_cache_expires  ON recommendation_cache(expires_at);