"""
PostgreSQL 기반 실험 성능 리포트 생성
파일: mlops/pipelines/performance_report.py
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(__file__))))

import pandas as pd
from db.connection import get_db_connection


def generate_performance_report(limit: int = 50) -> pd.DataFrame:
    """실험 성능 리포트를 데이터프레임으로 반환"""
    sql = f'''
        SELECT
            run_name,
            algorithm,
            CAST(metrics->>\'rmse\' AS NUMERIC) AS rmse,
            CAST(metrics->>\'r2\'   AS NUMERIC) AS r2,
            CAST(metrics->>\'cv_rmse\' AS NUMERIC) AS cv_rmse,
            train_duration,
            model_stage,
            created_at
        FROM experiment_log
        ORDER BY created_at DESC
        LIMIT {limit}
    '''
    with get_db_connection() as conn:
        df = pd.read_sql_query(sql, conn)

    df['created_at'] = pd.to_datetime(df['created_at'])
    for col in ['rmse', 'r2', 'cv_rmse']:
        if col in df.columns:
            df[col] = df[col].round(4)

    print('=== 성능 리포트 ===')
    print(df.to_string(index=False))
    return df


def generate_algorithm_comparison() -> pd.DataFrame:
    """알고리즘별 성능 비교 리포트"""
    sql = '''
        SELECT
            algorithm,
            COUNT(*) AS run_count,
            ROUND(AVG(CAST(metrics->>\'rmse\' AS NUMERIC)), 4) AS avg_rmse,
            ROUND(MIN(CAST(metrics->>\'rmse\' AS NUMERIC)), 4) AS best_rmse,
            ROUND(AVG(CAST(metrics->>\'r2\'   AS NUMERIC)), 4) AS avg_r2
        FROM experiment_log
        WHERE metrics->>\'rmse\' IS NOT NULL
        GROUP BY algorithm
        ORDER BY avg_rmse ASC
    '''
    with get_db_connection() as conn:
        df = pd.read_sql_query(sql, conn)

    print('\n=== 알고리즘별 성능 비교 ===')
    print(df.to_string(index=False))
    return df


if __name__ == '__main__':
    os.makedirs('reports', exist_ok=True)

    report = generate_performance_report(limit=50)
    report.to_csv('reports/performance_report.csv', index=False, encoding='utf-8-sig')
    print('\n리포트 저장: reports/performance_report.csv')

    algo_report = generate_algorithm_comparison()
    algo_report.to_csv('reports/algorithm_comparison.csv', index=False, encoding='utf-8-sig')
    print('리포트 저장: reports/algorithm_comparison.csv')
