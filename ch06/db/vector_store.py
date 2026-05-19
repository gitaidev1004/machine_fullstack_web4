"""
db/vector_store.py
pgvector 기반 벡터 저장 및 유사도 검색 모듈
"""
import numpy as np
import pandas as pd
from typing import List, Dict, Any, Optional
from pgvector.psycopg2 import register_vector
from db.connection import get_db_connection


# ──────────────────────────────────────────────
#  헬퍼 함수
# ──────────────────────────────────────────────
def init_vector_extension(conn) -> None:
    """psycopg2 연결에 pgvector 타입 어댑터 등록."""
    register_vector(conn)


# ──────────────────────────────────────────────
#  데이터 삽입
# ──────────────────────────────────────────────
def insert_news_embeddings(
    df: pd.DataFrame,
    embeddings: np.ndarray,
) -> int:
    """
    뉴스 데이터프레임과 임베딩 배열을 DB에 삽입.

    Args:
        df:         'title', 'content', 'category' 컬럼을 포함한 DataFrame
        embeddings: shape (n, dim) 의 NumPy 배열

    Returns:
        삽입된 행 수
    """
    with get_db_connection() as conn:
        init_vector_extension(conn)
        cur = conn.cursor()
        inserted = 0
        for i, (_, row) in enumerate(df.iterrows()):
            cur.execute(
                """
                INSERT INTO news_embeddings (title, content, category, embedding)
                VALUES (%s, %s, %s, %s)
                """,
                (
                    row["title"],
                    row["content"],
                    row.get("category"),
                    embeddings[i].tolist(),
                ),
            )
            inserted += 1
        conn.commit()
        print(f"[DB] 뉴스 {inserted}건 삽입 완료")
        return inserted


def insert_product_embeddings(
    df: pd.DataFrame,
    embeddings: np.ndarray,
) -> int:
    """
    상품 데이터프레임과 임베딩 배열을 DB에 삽입.

    Args:
        df:         'name', 'description', 'category', 'price' 컬럼 포함 DataFrame
        embeddings: shape (n, dim) 의 NumPy 배열

    Returns:
        삽입된 행 수
    """
    with get_db_connection() as conn:
        init_vector_extension(conn)
        cur = conn.cursor()
        inserted = 0
        for i, (_, row) in enumerate(df.iterrows()):
            cur.execute(
                """
                INSERT INTO product_embeddings
                    (name, description, category, price, embedding)
                VALUES (%s, %s, %s, %s, %s)
                """,
                (
                    row["name"],
                    row.get("description"),
                    row.get("category"),
                    row.get("price"),
                    embeddings[i].tolist(),
                ),
            )
            inserted += 1
        conn.commit()
        print(f"[DB] 상품 {inserted}건 삽입 완료")
        return inserted


# ──────────────────────────────────────────────
#  유사도 검색
# ──────────────────────────────────────────────
def search_similar_news(
    query_embedding: np.ndarray,
    top_k: int = 5,
    category_filter: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """
    코사인 유사도 기준으로 유사한 뉴스 기사를 검색.

    Args:
        query_embedding: 1D NumPy 배열 (쿼리 벡터)
        top_k:           반환할 결과 수
        category_filter: 카테고리 필터 (None이면 전체)

    Returns:
        [{id, title, content, category, similarity}, ...]
    """
    with get_db_connection() as conn:
        init_vector_extension(conn)
        cur = conn.cursor()

        qemb = query_embedding.tolist()

        if category_filter:
            cur.execute(
                """
                SELECT id, title, content, category,
                       1 - (embedding <=> %s::vector) AS similarity
                FROM   news_embeddings
                WHERE  category = %s
                ORDER  BY embedding <=> %s::vector
                LIMIT  %s
                """,
                (qemb, category_filter, qemb, top_k),
            )
        else:
            cur.execute(
                """
                SELECT id, title, content, category,
                       1 - (embedding <=> %s::vector) AS similarity
                FROM   news_embeddings
                ORDER  BY embedding <=> %s::vector
                LIMIT  %s
                """,
                (qemb, qemb, top_k),
            )

        rows = cur.fetchall()
        return [
            {
                "id":         r[0],
                "title":      r[1],
                "content":    r[2],
                "category":   r[3],
                "similarity": round(float(r[4]), 4),
            }
            for r in rows
        ]


def search_similar_products(
    query_embedding: np.ndarray,
    top_k: int = 5,
) -> List[Dict[str, Any]]:
    """
    코사인 유사도 기준으로 유사한 상품을 검색.

    Args:
        query_embedding: 1D NumPy 배열 (쿼리 벡터)
        top_k:           반환할 결과 수

    Returns:
        [{id, name, description, category, similarity}, ...]
    """
    with get_db_connection() as conn:
        init_vector_extension(conn)
        cur = conn.cursor()
        qemb = query_embedding.tolist()

        cur.execute(
            """
            SELECT id, name, description, category,
                   1 - (embedding <=> %s::vector) AS similarity
            FROM   product_embeddings
            ORDER  BY embedding <=> %s::vector
            LIMIT  %s
            """,
            (qemb, qemb, top_k),
        )
        rows = cur.fetchall()
        return [
            {
                "id":          r[0],
                "name":        r[1],
                "description": r[2],
                "category":    r[3],
                "similarity":  round(float(r[4]), 4),
            }
            for r in rows
        ]


def log_search(
    query_text: str,
    search_type: str,
    top_k: int,
    result_ids: List[int],
    latency_ms: float,
) -> None:
    """검색 요청을 search_log 테이블에 기록."""
    with get_db_connection() as conn:
        cur = conn.cursor()
        cur.execute(
            """
            INSERT INTO search_log
                (query_text, search_type, top_k, result_ids, latency_ms)
            VALUES (%s, %s, %s, %s, %s)
            """,
            (query_text, search_type, top_k, result_ids, latency_ms),
        )
        conn.commit()
