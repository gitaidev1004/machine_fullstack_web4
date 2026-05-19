-- ============================================================
--  5장 MLOps 기반 모델 관리 시스템 - DB 스키마
--  파일: db/schema_mlops.sql
-- ============================================================

-- MLOps 실험 로그 테이블
CREATE TABLE IF NOT EXISTS experiment_log (
    id              SERIAL PRIMARY KEY,
    experiment_name VARCHAR(200)   NOT NULL,  -- MLflow 실험 이름
    run_id          VARCHAR(50)    UNIQUE,     -- MLflow run_id
    run_name        VARCHAR(200),              -- 실험 실행 이름
    algorithm       VARCHAR(100),              -- 사용 알고리즘
    params          JSONB,                     -- 하이퍼파라미터 (JSON)
    metrics         JSONB,                     -- 성능 지표 (JSON)
    feature_count   INTEGER,                   -- 사용 특성 수
    train_rows      INTEGER,                   -- 학습 데이터 행 수
    model_version   VARCHAR(50),               -- 레지스트리 버전
    model_stage     VARCHAR(50),               -- 모델 상태 (Staging/Production/Archived)
    train_duration  NUMERIC(10,2),             -- 학습 소요 시간(초)
    created_at      TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    notes           TEXT                       -- 메모
);

-- 모델 성능 이력 테이블 (시계열 추적)
CREATE TABLE IF NOT EXISTS model_performance_log (
    id              SERIAL PRIMARY KEY,
    model_name      VARCHAR(200)   NOT NULL,
    model_version   VARCHAR(50),
    eval_date       DATE           NOT NULL,
    rmse            NUMERIC(12,4),
    r2              NUMERIC(8,4),
    mae             NUMERIC(12,4),
    sample_count    INTEGER,
    is_drift        BOOLEAN DEFAULT FALSE,
    created_at      TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

-- 예측 로그 테이블 (API 호출 이력)
CREATE TABLE IF NOT EXISTS prediction_log (
    id           SERIAL PRIMARY KEY,
    input_json   JSONB         NOT NULL,  -- 입력 특성 전체
    prediction   NUMERIC(12,4) NOT NULL,  -- 예측값
    model_ver    VARCHAR(50),             -- 모델 버전
    created_at   TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

-- 인덱스
CREATE INDEX IF NOT EXISTS idx_exp_log_name    ON experiment_log(experiment_name);
CREATE INDEX IF NOT EXISTS idx_exp_log_created ON experiment_log(created_at);
CREATE INDEX IF NOT EXISTS idx_perf_log_model  ON model_performance_log(model_name, eval_date);
CREATE INDEX IF NOT EXISTS idx_pred_log_created ON prediction_log(created_at);
CREATE INDEX IF NOT EXISTS idx_pred_log_model   ON prediction_log(model_ver);
