"""
service/vector_search_service.py
벡터 검색 핵심 서비스 — 싱글톤 모델 관리 및 검색 로직
"""
import os
import numpy as np
from sentence_transformers import SentenceTransformer
from db.vector_store import (
    search_similar_news,
    search_similar_products,
    log_search,
)
from service.text_preprocessor import clean_text
from typing import List, Dict, Any, Optional
import time

# 환경 변수에서 모델명 읽기
MODEL_NAME = os.getenv("EMBEDDING_MODEL", "paraphrase-multilingual-MiniLM-L12-v2")

# ── 싱글톤 모델 인스턴스
_model: Optional[SentenceTransformer] = None


def get_model() -> SentenceTransformer:
    """
    모델 싱글톤 반환 (최초 호출 시 로드).

    Returns:
        로드된 SentenceTransformer 모델 인스턴스
    """
    global _model
    if _model is None:
        print(f"[VectorSearchService] 임베딩 모델 로드 중: {MODEL_NAME}")
        _model = SentenceTransformer(MODEL_NAME)
        dim = _model.get_sentence_embedding_dimension()
        print(f"[VectorSearchService] 로드 완료. 차원: {dim}")
    return _model


def encode_query(query: str) -> np.ndarray:
    """
    쿼리 텍스트를 정제 후 임베딩.

    Args:
        query: 사용자 입력 쿼리

    Returns:
        L2 정규화된 1D NumPy 배열
    """
    cleaned = clean_text(query)
    model   = get_model()
    return model.encode(
        cleaned,
        normalize_embeddings=True,
        convert_to_numpy=True,
    )


def search_news(
    query: str,
    top_k: int = 5,
    category: Optional[str] = None,
    enable_logging: bool = True,
) -> List[Dict[str, Any]]:
    """
    뉴스 유사도 검색 서비스.

    Args:
        query:          검색 쿼리 텍스트
        top_k:          반환할 결과 수
        category:       카테고리 필터 (None이면 전체)
        enable_logging: 검색 로그 DB 저장 여부

    Returns:
        유사 뉴스 목록 [{id, title, content, category, similarity}, ...]
    """
    start_time = time.time()
    emb        = encode_query(query)
    results    = search_similar_news(emb, top_k, category)
    latency_ms = (time.time() - start_time) * 1000

    if enable_logging and results:
        try:
            log_search(
                query_text=query,
                search_type="news",
                top_k=top_k,
                result_ids=[r["id"] for r in results],
                latency_ms=round(latency_ms, 2),
            )
        except Exception:
            pass  # 로그 실패가 서비스에 영향 주지 않도록

    return results


def search_products(
    query: str,
    top_k: int = 5,
    enable_logging: bool = True,
) -> List[Dict[str, Any]]:
    """
    유사 상품 검색 서비스.

    Args:
        query:          검색 쿼리 텍스트
        top_k:          반환할 결과 수
        enable_logging: 검색 로그 DB 저장 여부

    Returns:
        유사 상품 목록 [{id, name, description, category, similarity}, ...]
    """
    start_time = time.time()
    emb        = encode_query(query)
    results    = search_similar_products(emb, top_k)
    latency_ms = (time.time() - start_time) * 1000

    if enable_logging and results:
        try:
            log_search(
                query_text=query,
                search_type="product",
                top_k=top_k,
                result_ids=[r["id"] for r in results],
                latency_ms=round(latency_ms, 2),
            )
        except Exception:
            pass

    return results


def get_product_recommendations(
    product_id: int,
    top_k: int = 5,
) -> List[Dict[str, Any]]:
    """
    특정 상품 ID와 유사한 상품 추천 (자기 자신 제외).

    Args:
        product_id: 기준 상품 ID
        top_k:      반환할 추천 수

    Returns:
        유사 상품 목록 (product_id 제외)
    """
    from db.connection import get_db_connection
    from pgvector.psycopg2 import register_vector

    # 기준 상품의 임베딩 조회
    with get_db_connection() as conn:
        register_vector(conn)
        cur = conn.cursor()
        cur.execute(
            "SELECT embedding FROM product_embeddings WHERE id = %s",
            (product_id,),
        )
        row = cur.fetchone()
        if not row:
            return []
        base_emb = np.array(row[0], dtype=np.float32)

    # 유사 상품 검색 (top_k + 1: 자기 자신 포함 가능성 대비)
    results = search_similar_products(base_emb, top_k + 1)

    # 자기 자신 제외
    filtered = [r for r in results if r["id"] != product_id]
    return filtered[:top_k]
