from typing import List, Dict
from db.connection import get_db_connection

def get_popular_movies(top_k: int = 10,
                        genre: str = None) -> List[Dict]:
    """신규 사용자용 인기 영화 추천 (콜드 스타트 fallback)"""
    with get_db_connection() as conn:
        cur = conn.cursor()
        if genre:
            cur.execute('''
                SELECT m.item_id, m.title, m.genres,
                       COUNT(r.user_id) AS cnt,
                       AVG(r.rating) AS avg_rating
                FROM ml_movies m
                JOIN ml_ratings r ON m.item_id = r.item_id
                WHERE m.genres LIKE %s
                GROUP BY m.item_id, m.title, m.genres
                HAVING COUNT(r.user_id) >= 50
                ORDER BY avg_rating DESC, cnt DESC
                LIMIT %s
            ''', (f'%{genre}%', top_k))
        else:
            cur.execute('''
                SELECT m.item_id, m.title, m.genres,
                       COUNT(r.user_id) AS cnt,
                       AVG(r.rating) AS avg_rating
                FROM ml_movies m
                JOIN ml_ratings r ON m.item_id = r.item_id
                GROUP BY m.item_id, m.title, m.genres
                HAVING COUNT(r.user_id) >= 100
                ORDER BY cnt DESC, avg_rating DESC
                LIMIT %s
            ''', (top_k,))
        rows = cur.fetchall()

    return [
        {'item_id': r[0], 'title': r[1], 'genres': r[2],
         'score': round(float(r[4] or 0), 4)}
        for r in rows
    ]


def recommend_with_fallback(
    user_id: int, top_k: int = 10) -> tuple:
    """임베딩 있으면 Node2Vec, 없으면 인기 영화로 fallback"""
    from service.movie_service import recommend_movies_for_user
    from service.movie_service import get_word_vectors

    wv  = get_word_vectors()
    uid = f'u_{user_id}'

    if uid in wv:
        # 기존 사용자: Node2Vec 협업 필터링
        recs = recommend_movies_for_user(user_id, top_k)
        return recs, 'node2vec'
    else:
        # 신규/비활성 사용자: 인기 영화 fallback
        recs = get_popular_movies(top_k)
        return recs, 'popularity_fallback'