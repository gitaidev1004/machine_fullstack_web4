"""
service/hybrid_search.py
하이브리드 검색 서비스 — 키워드(FTS) + 벡터 검색 결합 (RRF)
"""
from typing import List, Dict, Any
from db.connection import get_db_connection
from db.vector_store import search_similar_news
from service.vector_search_service import encode_query


def keyword_search(
    query: str,
    top_k: int = 10,
) -> List[Dict[str, Any]]:
    """
    PostgreSQL 전문 검색(Full-Text Search)으로 뉴스 검색.

    Args:
        query: 검색 키워드
        top_k: 반환할 결과 수

    Returns:
        [{id, title, content, category, keyword_score}, ...]
    """
    with get_db_connection() as conn:
        cur = conn.cursor()
        cur.execute(
            """
            SELECT id, title, content, category,
                   ts_rank(
                       to_tsvector('simple', content),
                       plainto_tsquery('simple', %s)
                   ) AS score
            FROM   news_embeddings
            WHERE  to_tsvector('simple', content)
                   @@ plainto_tsquery('simple', %s)
            ORDER  BY score DESC
            LIMIT  %s
            """,
            (query, query, top_k),
        )
        return [
            {
                "id":            r[0],
                "title":         r[1],
                "content":       r[2],
                "category":      r[3],
                "keyword_score": float(r[4]),
            }
            for r in cur.fetchall()
        ]


def hybrid_search(
    query: str,
    top_k: int = 5,
    alpha: float = 0.5,
) -> List[Dict[str, Any]]:
    """
    키워드 검색 + 벡터 검색을 RRF(Reciprocal Rank Fusion)로 결합.

    Args:
        query: 검색 쿼리
        top_k: 반환할 결과 수
        alpha: 벡터 검색 가중치 (0=키워드만, 1=벡터만, 0.5=균등)

    Returns:
        RRF 점수 기준 정렬된 결과 [{..., hybrid_score}, ...]
    """
    # 1. 벡터 검색 결과
    q_emb   = encode_query(query)
    vec_res = search_similar_news(q_emb, top_k * 2)

    # 2. 키워드 검색 결과
    kw_res = keyword_search(query, top_k * 2)

    # 3. RRF(Reciprocal Rank Fusion) 점수 계산
    #    RRF(rank) = 1 / (k + rank),  k=60 권장
    rrf_k  = 60
    scores: Dict[int, float] = {}

    for rank, item in enumerate(vec_res, 1):
        scores[item["id"]] = (
            scores.get(item["id"], 0.0) + alpha * (1.0 / (rrf_k + rank))
        )

    for rank, item in enumerate(kw_res, 1):
        scores[item["id"]] = (
            scores.get(item["id"], 0.0) + (1.0 - alpha) * (1.0 / (rrf_k + rank))
        )

    # 4. 상위 top_k 선택
    top_ids = sorted(scores, key=scores.__getitem__, reverse=True)[:top_k]

    # ID → 결과 매핑
    id_map: Dict[int, dict] = {}
    for r in vec_res + kw_res:
        if r["id"] not in id_map:
            id_map[r["id"]] = r

    return [
        {**id_map[i], "hybrid_score": round(scores[i], 6)}
        for i in top_ids
        if i in id_map
    ]


# ── 사용 예시
if __name__ == "__main__":
    query = "AI 반도체 기술"
    print(f"하이브리드 검색: '{query}'")
    print("=" * 60)

    results = hybrid_search(query, top_k=5, alpha=0.5)
    for i, r in enumerate(results, 1):
        print(f"{i}. [{r['hybrid_score']:.6f}] {r['title']} ({r['category']})")
