import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from gensim.models import KeyedVectors
from db.connection import get_db_connection
from typing import List, Dict, Tuple

# 모델 로드 (서버 시작 시 1회만 수행)
_WV = None

def get_word_vectors() -> KeyedVectors:
    global _WV
    if _WV is None:
        _WV = KeyedVectors.load_word2vec_format(
            'model/saved/movie_node2vec.bin', binary=True)
    return _WV


def recommend_movies_for_user(
    user_id: int,
    top_k: int = 10,
    min_rating_threshold: float = 3.5
) -> List[Dict]:
    """사용자에게 영화 추천 (Node2Vec 기반 협업 필터링)"""
    wv  = get_word_vectors()
    uid = f'u_{user_id}'

    if uid not in wv:
        return []  # 미등록 사용자

    # 대상 사용자와 가장 유사한 영화 노드 검색
    similar = wv.most_similar(uid, topn=top_k * 3)
    movie_candidates = [
        (node, score) for node, score in similar
        if node.startswith('m_')
    ]

    # 이미 시청한 영화 조회
    with get_db_connection() as conn:
        cur = conn.cursor()
        cur.execute('SELECT item_id FROM ml_ratings WHERE user_id = %s',
                    (user_id,))
        seen = {r[0] for r in cur.fetchall()}

        # 추천 후보 영화 상세 정보 조회
        candidate_ids = [int(n.replace('m_', ''))
                         for n, _ in movie_candidates]
        if not candidate_ids:
            return []

        ph = ','.join(['%s'] * len(candidate_ids))
        cur.execute(f'SELECT item_id, title, genres FROM ml_movies'
                    f' WHERE item_id IN ({ph})',
                    candidate_ids)
        movie_info = {r[0]: {'title': r[1], 'genres': r[2]}
                      for r in cur.fetchall()}

    # 미시청 영화만 필터링하여 반환
    results = []
    for node, score in movie_candidates:
        item_id = int(node.replace('m_', ''))
        if item_id not in seen and item_id in movie_info:
            info = movie_info[item_id]
            results.append({
                'item_id': item_id,
                'title':   info['title'],
                'genres':  info['genres'],
                'score':   round(float(score), 4)
            })
        if len(results) >= top_k:
            break

    return results


def find_similar_movies(item_id: int, top_k: int = 5) -> List[Dict]:
    """입력 영화와 유사한 영화 검색 (콘텐츠 추천 보완)"""
    wv  = get_word_vectors()
    mid = f'm_{item_id}'

    if mid not in wv:
        return []

    similar = wv.most_similar(mid, topn=top_k + 1)
    movie_nodes = [(n, s) for n, s in similar if n.startswith('m_')]

    with get_db_connection() as conn:
        cur = conn.cursor()
        ids = [int(n.replace('m_', '')) for n, _ in movie_nodes[:top_k]]
        ph  = ','.join(['%s'] * len(ids))
        cur.execute(f'SELECT item_id, title, genres FROM ml_movies'
                    f' WHERE item_id IN ({ph})', ids)
        info = {r[0]: (r[1], r[2]) for r in cur.fetchall()}

    return [
        {'item_id': int(n.replace('m_', '')),
         'title':  info.get(int(n.replace('m_','')),('',))[0],
         'score':  round(float(s), 4)}
        for n, s in movie_nodes[:top_k]
        if int(n.replace('m_', '')) in info
    ]