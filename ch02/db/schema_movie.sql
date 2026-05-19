-- 영화 추천 시스템 전용 스키마
CREATE TABLE IF NOT EXISTS ml_users (
    user_id   INT PRIMARY KEY,
    age       SMALLINT,
    gender    CHAR(1),
    occupation VARCHAR(50)
);

CREATE TABLE IF NOT EXISTS ml_movies (
    item_id   INT PRIMARY KEY,
    title     VARCHAR(300) NOT NULL,
    genres    VARCHAR(200)  -- 파이프 구분 장르 목록
);

CREATE TABLE IF NOT EXISTS ml_ratings (
    user_id   INT  NOT NULL REFERENCES ml_users(user_id),
    item_id   INT  NOT NULL REFERENCES ml_movies(item_id),
    rating    NUMERIC(3,1) NOT NULL,
    rated_at  TIMESTAMP,
    PRIMARY KEY (user_id, item_id)
);

CREATE INDEX idx_ml_ratings_user ON ml_ratings(user_id);
CREATE INDEX idx_ml_ratings_item ON ml_ratings(item_id);
CREATE INDEX idx_ml_ratings_val  ON ml_ratings(rating DESC);

-- 노드 임베딩 테이블 (영화 전용)
CREATE TABLE IF NOT EXISTS ml_embeddings (
    node_id   VARCHAR(30) PRIMARY KEY,  -- 'u_1', 'm_101'
    node_type VARCHAR(10),              -- 'user', 'movie'
    embedding FLOAT[]
);