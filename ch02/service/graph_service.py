import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from db.connection import get_db_connection
from typing import List, Tuple

def get_similar_users(user_id: int,
                       model_ver: str = '1.0',
                       top_k: int = 10) -> List[Tuple[int, float]]:
    """임베딩 코사인 유사도 기반 유사 사용자 검색"""
    node_id = f'u_{user_id}'

    with get_db_connection() as conn:
        cur = conn.cursor()

        # 대상 사용자 임베딩 조회
        cur.execute('''
            SELECT embedding FROM node_embeddings
            WHERE node_id = %s AND model_ver = %s
        ''', (node_id, model_ver))
        row = cur.fetchone()
        if row is None:
            return []
        target_emb = np.array(row[0]).reshape(1, -1)

        # 모든 사용자 임베딩 조회
        cur.execute('''
            SELECT node_id, embedding FROM node_embeddings
            WHERE node_type = 'user' AND model_ver = %s
              AND node_id != %s
        ''', (model_ver, node_id))
        rows = cur.fetchall()

    if not rows:
        return []

    other_ids  = [r[0] for r in rows]
    other_embs = np.array([r[1] for r in rows])

    # 코사인 유사도 계산
    sims = cosine_similarity(target_emb, other_embs)[0]
    top_indices = np.argsort(sims)[::-1][:top_k]

    results = []
    for idx in top_indices:
        uid = int(other_ids[idx].replace('u_', ''))
        results.append((uid, float(sims[idx])))
    return results


def get_recommendations(user_id: int,
                         model_ver: str = '1.0',
                         top_k: int = 10) -> List[Tuple[int, float]]:
    """유사 사용자 기반 협업 필터링 추천"""
    similar_users = get_similar_users(user_id, model_ver, top_k=20)
    if not similar_users:
        return []

    # 대상 사용자가 이미 구매한 상품
    with get_db_connection() as conn:
        cur = conn.cursor()
        cur.execute('''
            SELECT item_id FROM interactions WHERE user_id = %s
        ''', (user_id,))
        already_seen = {r[0] for r in cur.fetchall()}

        # 유사 사용자들의 구매 상품 집계
        sim_user_ids = [uid for uid, _ in similar_users]
        placeholders = ','.join(['%s'] * len(sim_user_ids))
        cur.execute(f'''
            SELECT item_id, COUNT(*) as cnt, AVG(rating) as avg_rating
            FROM interactions
            WHERE user_id IN ({placeholders})
              AND item_id NOT IN (
                  SELECT item_id FROM interactions WHERE user_id = %s)
            GROUP BY item_id
            ORDER BY cnt DESC, avg_rating DESC
            LIMIT %s
        ''', (*sim_user_ids, user_id, top_k))
        recs = [(r[0], float(r[2] or 0)) for r in cur.fetchall()]

    return recs
ml-fullstack/
  ├── api/
  │   ├── main.py                    # FastAPI 진입점
  │   ├── routers/
  │   │   ├── recommend.py           # 추천 API 라우터
  │   │   └── graph_admin.py         # 그래프 관리 API
  │   └── schemas/
  │       └── recommend_schema.py    # 입출력 스키마
  ├── service/
  │   └── graph_service.py           # 추천 비즈니스 로직
  ├── model/
  │   └── saved/
  │       ├── node2vec.bin           # Node2Vec 임베딩
  │       └── gcn_embeddings.npy     # GCN 임베딩
  └── db/
      ├── connection.py
      └── schema_graph.sql