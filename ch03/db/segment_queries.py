"""
db/segment_queries.py
고객 세그먼트 조회 쿼리 함수 모음
"""

import pandas as pd
from db.connection import get_db_connection


def get_segment_summary(snapshot_date: str = None) -> pd.DataFrame:
    """
    세그먼트별 고객 수 및 RFM 평균 요약 조회

    Args:
        snapshot_date: 'YYYY-MM-DD' 형식. None이면 가장 최신 기준 날짜 사용.

    Returns:
        DataFrame: segment_name, customer_count, avg_recency,
                   avg_frequency, avg_monetary
    """
    if snapshot_date:
        date_filter = f"AND cs.snapshot_date = '{snapshot_date}'"
    else:
        date_filter = (
            "AND cs.snapshot_date = ("
            "SELECT MAX(snapshot_date) FROM customer_segments)"
        )

    query = f"""
        SELECT
            cs.segment_name,
            COUNT(*)                    AS customer_count,
            ROUND(AVG(cr.recency),  1)  AS avg_recency,
            ROUND(AVG(cr.frequency),1)  AS avg_frequency,
            ROUND(AVG(cr.monetary), 0)  AS avg_monetary
        FROM customer_segments cs
        JOIN customer_rfm cr
            ON cs.customer_id   = cr.customer_id
           AND cs.snapshot_date = cr.snapshot_date
        WHERE 1=1 {date_filter}
        GROUP BY cs.segment_name
        ORDER BY customer_count DESC
    """
    with get_db_connection() as conn:
        return pd.read_sql_query(query, conn)


def get_customers_by_segment(
    segment: str,
    limit: int = 100
) -> pd.DataFrame:
    """
    특정 세그먼트의 고객 목록 조회 (최신 기준 날짜)

    Args:
        segment: 세그먼트 이름 (예: 'Champions', 'At Risk')
        limit:   반환할 최대 고객 수 (기본 100명)

    Returns:
        DataFrame: customer_id, segment_name, recency,
                   frequency, monetary, created_at
    """
    query = """
        SELECT
            cs.customer_id,
            cs.segment_name,
            cr.recency,
            cr.frequency,
            cr.monetary,
            cs.created_at
        FROM customer_segments cs
        JOIN customer_rfm cr
          ON cs.customer_id   = cr.customer_id
         AND cs.snapshot_date = cr.snapshot_date
        WHERE cs.segment_name = %s
          AND cs.snapshot_date = (
              SELECT MAX(snapshot_date)
              FROM customer_segments
          )
        ORDER BY cr.monetary DESC
        LIMIT %s
    """
    with get_db_connection() as conn:
        return pd.read_sql_query(query, conn, params=(segment, limit))


def get_customer_segment_history(customer_id: str) -> pd.DataFrame:
    """
    특정 고객의 시간에 따른 세그먼트 변화 이력 조회

    Args:
        customer_id: 고객 ID

    Returns:
        DataFrame: snapshot_date, segment_name, cluster_id,
                   recency, frequency, monetary
    """
    query = """
        SELECT
            cs.snapshot_date,
            cs.segment_name,
            cs.cluster_id,
            cs.confidence,
            cr.recency,
            cr.frequency,
            cr.monetary
        FROM customer_segments cs
        JOIN customer_rfm cr
          ON cs.customer_id   = cr.customer_id
         AND cs.snapshot_date = cr.snapshot_date
        WHERE cs.customer_id = %s
        ORDER BY cs.snapshot_date ASC
    """
    with get_db_connection() as conn:
        return pd.read_sql_query(query, conn, params=(customer_id,))


def get_segment_trend(days: int = 30) -> pd.DataFrame:
    """
    최근 N일간 세그먼트별 고객 수 추이 조회

    Args:
        days: 조회할 기간 (일수)

    Returns:
        DataFrame: snapshot_date, segment_name, customer_count
    """
    query = """
        SELECT
            snapshot_date,
            segment_name,
            COUNT(*) AS customer_count
        FROM customer_segments
        WHERE snapshot_date >= CURRENT_DATE - INTERVAL '%s days'
        GROUP BY snapshot_date, segment_name
        ORDER BY snapshot_date ASC, segment_name ASC
    """
    with get_db_connection() as conn:
        return pd.read_sql_query(query, conn, params=(days,))


if __name__ == '__main__':
    print('=== 세그먼트 요약 ===')
    try:
        summary = get_segment_summary()
        print(summary.to_string(index=False))
    except Exception as e:
        print(f'조회 실패: {e}')
        print('DB 연결 및 스키마 설정을 확인하세요.')
