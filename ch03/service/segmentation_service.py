"""
service/segmentation_service.py
고객 RFM 데이터 및 군집 결과를 PostgreSQL에 저장하는 서비스
"""

import pandas as pd
import psycopg2.extras
from db.connection import get_db_connection
from datetime import date
from typing import Optional


MODEL_VER = 'kmeans_v1.0'


def upsert_customers(rfm_df: pd.DataFrame) -> int:
    """
    고객 기본 정보를 customers 테이블에 upsert

    Args:
        rfm_df: CustomerID 컬럼을 포함한 DataFrame

    Returns:
        처리된 고객 수
    """
    records = [
        (str(row.CustomerID),)
        for row in rfm_df.itertuples(index=False)
    ]

    sql = """
        INSERT INTO customers (customer_id)
        VALUES %s
        ON CONFLICT (customer_id) DO NOTHING
    """

    with get_db_connection() as conn:
        cur = conn.cursor()
        psycopg2.extras.execute_values(cur, sql, records)
        conn.commit()
    return len(records)


def save_rfm_to_db(
    rfm_df: pd.DataFrame,
    snapshot_date: Optional[date] = None
) -> int:
    """
    RFM 특성값을 customer_rfm 테이블에 배치 저장 (upsert)

    Args:
        rfm_df:        RFM DataFrame (CustomerID, recency,
                       frequency, monetary, r_score, f_score,
                       m_score, rfm_score 컬럼 포함)
        snapshot_date: 기준 날짜. None이면 오늘 날짜 사용.

    Returns:
        저장된 레코드 수
    """
    if snapshot_date is None:
        snapshot_date = date.today()

    # customers 테이블 먼저 upsert
    upsert_customers(rfm_df)

    records = []
    for row in rfm_df.itertuples(index=False):
        records.append((
            str(row.CustomerID),
            snapshot_date,
            int(row.recency),
            int(row.frequency),
            float(row.monetary),
            int(getattr(row, 'r_score', 0)),
            int(getattr(row, 'f_score', 0)),
            int(getattr(row, 'm_score', 0)),
            int(getattr(row, 'rfm_score', 0)),
        ))

    sql = """
        INSERT INTO customer_rfm
            (customer_id, snapshot_date, recency, frequency, monetary,
             r_score, f_score, m_score, rfm_score)
        VALUES %s
        ON CONFLICT (customer_id, snapshot_date) DO UPDATE SET
            recency   = EXCLUDED.recency,
            frequency = EXCLUDED.frequency,
            monetary  = EXCLUDED.monetary,
            r_score   = EXCLUDED.r_score,
            f_score   = EXCLUDED.f_score,
            m_score   = EXCLUDED.m_score,
            rfm_score = EXCLUDED.rfm_score
    """

    with get_db_connection() as conn:
        cur = conn.cursor()
        psycopg2.extras.execute_values(cur, sql, records, page_size=500)
        conn.commit()
        print(f'{len(records):,}명의 RFM 저장 완료 (기준일: {snapshot_date})')
    return len(records)


def save_segments_to_db(
    seg_df: pd.DataFrame,
    snapshot_date: Optional[date] = None,
    model_ver: str = MODEL_VER
) -> int:
    """
    군집 레이블을 customer_segments 테이블에 배치 저장 (upsert)

    Args:
        seg_df:        세그먼트 DataFrame (CustomerID, cluster,
                       segment 컬럼 포함)
        snapshot_date: 기준 날짜. None이면 오늘 날짜 사용.
        model_ver:     모델 버전 문자열

    Returns:
        저장된 레코드 수
    """
    if snapshot_date is None:
        snapshot_date = date.today()

    records = [
        (
            str(row.CustomerID),
            snapshot_date,
            int(row.cluster),
            str(row.segment),
            model_ver,
        )
        for row in seg_df.itertuples(index=False)
    ]

    sql = """
        INSERT INTO customer_segments
            (customer_id, snapshot_date, cluster_id,
             segment_name, model_ver)
        VALUES %s
        ON CONFLICT (customer_id, snapshot_date, model_ver) DO UPDATE SET
            cluster_id   = EXCLUDED.cluster_id,
            segment_name = EXCLUDED.segment_name
    """

    with get_db_connection() as conn:
        cur = conn.cursor()
        psycopg2.extras.execute_values(cur, sql, records, page_size=500)
        conn.commit()
        print(f'{len(records):,}명의 세그먼트 저장 완료 '
              f'(기준일: {snapshot_date}, 모델: {model_ver})')
    return len(records)


def save_all(
    rfm_seg_df: pd.DataFrame,
    snapshot_date: Optional[date] = None
) -> dict:
    """
    RFM + 세그먼트를 한 번에 저장

    Args:
        rfm_seg_df:    RFM + segment 컬럼이 모두 포함된 DataFrame
        snapshot_date: 기준 날짜

    Returns:
        {'rfm': n, 'segments': n}
    """
    n_rfm = save_rfm_to_db(rfm_seg_df, snapshot_date)
    n_seg = save_segments_to_db(rfm_seg_df, snapshot_date)
    return {'rfm': n_rfm, 'segments': n_seg}


# ── 직접 실행 시: CSV 결과를 DB에 일괄 저장
if __name__ == '__main__':
    import os

    CLUSTERED_PATH = 'data/processed/rfm_clustered.csv'
    if not os.path.exists(CLUSTERED_PATH):
        print(f'[오류] {CLUSTERED_PATH} 파일이 없습니다.')
        print('먼저 model/clustering/kmeans_model.py 를 실행하세요.')
        exit(1)

    df = pd.read_csv(CLUSTERED_PATH)
    print(f'데이터 로드: {len(df):,}명')

    try:
        result = save_all(df)
        print(f'\n=== DB 저장 완료 ===')
        print(f'RFM      저장: {result["rfm"]:,}건')
        print(f'세그먼트 저장: {result["segments"]:,}건')
    except Exception as e:
        print(f'\n[오류] DB 저장 실패: {e}')
        print('DB 연결 설정(.env)과 스키마(db/segmentation_schema.sql) 확인 필요')
