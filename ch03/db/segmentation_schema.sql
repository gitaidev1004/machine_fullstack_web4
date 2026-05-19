-- =================================================
-- db/segmentation_schema.sql
-- 고객 세분화 관리 스키마
-- =================================================

-- 1. 고객 기본 정보
CREATE TABLE IF NOT EXISTS customers (
    customer_id   VARCHAR(20) PRIMARY KEY,
    country       VARCHAR(50),
    first_order   DATE,
    last_order    DATE,
    created_at    TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

-- 2. RFM 특성값 (분석 시점별 스냅샷)
CREATE TABLE IF NOT EXISTS customer_rfm (
    id            SERIAL PRIMARY KEY,
    customer_id   VARCHAR(20) REFERENCES customers(customer_id),
    snapshot_date DATE        NOT NULL,
    recency       INTEGER     NOT NULL,      -- 마지막 구매 후 일수
    frequency     INTEGER     NOT NULL,      -- 구매 횟수
    monetary      NUMERIC(12,2) NOT NULL,    -- 총 구매 금액
    r_score       SMALLINT,                  -- R 점수 (1-5)
    f_score       SMALLINT,                  -- F 점수 (1-5)
    m_score       SMALLINT,                  -- M 점수 (1-5)
    rfm_score     SMALLINT,                  -- 종합 점수
    created_at    TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    UNIQUE(customer_id, snapshot_date)
);

-- 3. 군집화 결과
CREATE TABLE IF NOT EXISTS customer_segments (
    id            SERIAL PRIMARY KEY,
    customer_id   VARCHAR(20) REFERENCES customers(customer_id),
    snapshot_date DATE        NOT NULL,
    cluster_id    SMALLINT    NOT NULL,      -- 군집 번호 (0~K-1)
    segment_name  VARCHAR(50),              -- Champions, At Risk 등
    model_ver     VARCHAR(20),              -- 모델 버전
    confidence    NUMERIC(5,4),             -- 군집 소속 신뢰도
    created_at    TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    UNIQUE(customer_id, snapshot_date, model_ver)
);

-- 인덱스
CREATE INDEX IF NOT EXISTS idx_rfm_customer   ON customer_rfm(customer_id);
CREATE INDEX IF NOT EXISTS idx_rfm_snapshot   ON customer_rfm(snapshot_date);
CREATE INDEX IF NOT EXISTS idx_seg_segment    ON customer_segments(segment_name);
CREATE INDEX IF NOT EXISTS idx_seg_snapshot   ON customer_segments(snapshot_date);
CREATE INDEX IF NOT EXISTS idx_seg_customer   ON customer_segments(customer_id);

-- 조회용 뷰: 최신 세그먼트 + RFM 통합
CREATE OR REPLACE VIEW v_latest_customer_segments AS
SELECT
    cs.customer_id,
    cs.segment_name,
    cs.cluster_id,
    cs.confidence,
    cs.model_ver,
    cr.recency,
    cr.frequency,
    cr.monetary,
    cr.r_score,
    cr.f_score,
    cr.m_score,
    cs.snapshot_date
FROM customer_segments cs
JOIN customer_rfm cr
    ON cs.customer_id   = cr.customer_id
   AND cs.snapshot_date = cr.snapshot_date
WHERE cs.snapshot_date = (
    SELECT MAX(snapshot_date) FROM customer_segments
);
