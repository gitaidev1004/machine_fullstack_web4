-- ============================================================
--  5장 MLOps 기반 모델 관리 시스템 - 성능 분석 쿼리
--  파일: db/analysis_queries.sql
-- ============================================================

-- 1. 최근 10개 실험의 RMSE 추이 조회
SELECT
    run_name,
    algorithm,
    ROUND(CAST(metrics->>'rmse' AS NUMERIC), 4) AS rmse,
    ROUND(CAST(metrics->>'r2'   AS NUMERIC), 4) AS r2,
    train_duration,
    created_at
FROM experiment_log
ORDER BY created_at DESC
LIMIT 10;

-- 2. 알고리즘별 평균 성능 비교
SELECT
    algorithm,
    COUNT(*) AS run_count,
    ROUND(AVG(CAST(metrics->>'rmse' AS NUMERIC)), 4) AS avg_rmse,
    ROUND(MIN(CAST(metrics->>'rmse' AS NUMERIC)), 4) AS best_rmse,
    ROUND(AVG(CAST(metrics->>'r2'   AS NUMERIC)), 4) AS avg_r2
FROM experiment_log
GROUP BY algorithm
ORDER BY avg_rmse ASC;

-- 3. 성능 저하 감지: 최근 3개 run 평균 RMSE > 전체 평균 RMSE의 110%
WITH recent AS (
    SELECT AVG(CAST(metrics->>'rmse' AS NUMERIC)) AS recent_rmse
    FROM (
        SELECT metrics FROM experiment_log
        ORDER BY created_at DESC LIMIT 3
    ) t
),
overall AS (
    SELECT AVG(CAST(metrics->>'rmse' AS NUMERIC)) AS avg_rmse
    FROM experiment_log
)
SELECT
    ROUND(r.recent_rmse, 4) AS recent_rmse,
    ROUND(o.avg_rmse, 4)    AS overall_avg_rmse,
    CASE WHEN r.recent_rmse > o.avg_rmse * 1.1
         THEN '⚠️  재학습 필요'
         ELSE '✅ 정상'
    END AS status
FROM recent r, overall o;

-- 4. 모델 버전별 예측 건수 조회
SELECT
    model_ver,
    COUNT(*)                         AS prediction_count,
    ROUND(AVG(prediction), 4)        AS avg_prediction,
    MIN(created_at)                  AS first_used,
    MAX(created_at)                  AS last_used
FROM prediction_log
GROUP BY model_ver
ORDER BY last_used DESC;

-- 5. 일별 예측 건수 추이 (최근 30일)
SELECT
    DATE(created_at)         AS predict_date,
    model_ver,
    COUNT(*)                 AS daily_count,
    ROUND(AVG(prediction), 4) AS avg_pred
FROM prediction_log
WHERE created_at >= CURRENT_DATE - INTERVAL '30 days'
GROUP BY DATE(created_at), model_ver
ORDER BY predict_date DESC;

-- 6. 성능 이력 시계열 조회
SELECT
    eval_date,
    model_name,
    model_version,
    rmse,
    r2,
    is_drift
FROM model_performance_log
ORDER BY eval_date DESC, model_name;
