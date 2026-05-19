import json
from datetime import datetime, timedelta
from db.connection import get_db_connection
from typing import Optional, List

CACHE_TTL_HOURS = 6  # 캐시 유효 시간 (6시간)

def get_cached_recommendations(
    user_id: int, model_ver: str
) -> Optional[List[dict]]:
    """DB 캐시에서 추천 결과 조회 (만료 여부 확인)"""
    with get_db_connection() as conn:
        cur = conn.cursor()
        cur.execute('''
            SELECT recommended_items FROM recommendation_cache
            WHERE user_id = %s AND model_ver = %s
              AND expires_at > NOW()
        ''', (user_id, model_ver))
        row = cur.fetchone()
    return row[0] if row else None


def set_cached_recommendations(
    user_id: int,
    model_ver: str,
    recommendations: List[dict],
    ttl_hours: int = CACHE_TTL_HOURS
) -> None:
    """추천 결과를 DB 캐시에 저장"""
    expires_at = datetime.now() + timedelta(hours=ttl_hours)
    with get_db_connection() as conn:
        cur = conn.cursor()
        cur.execute('''
            INSERT INTO recommendation_cache
                (user_id, model_ver, recommended_items, expires_at)
            VALUES (%s, %s, %s, %s)
            ON CONFLICT (user_id, model_ver) DO UPDATE
                SET recommended_items = EXCLUDED.recommended_items,
                    expires_at        = EXCLUDED.expires_at,
                    created_at        = NOW()
        ''', (user_id, model_ver, json.dumps(recommendations), expires_at))
        conn.commit()
# 서비스 실행
uvicorn api.main:app --reload --host 0.0.0.0 --port 8000

# Swagger UI 접속
# http://localhost:8000/docs

# 추천 API 테스트 (curl)
curl -X POST http://localhost:8000/recommend/ \
  -H 'Content-Type: application/json' \
  -d '{"user_id": 1, "top_k": 5, "model_type": "node2vec"}'

# 예상 응답
# {
#   "user_id": 1,
#   "recommendations": [
#     {"item_id": 50,  "title": "Star Wars (1977)", "score": 0.9231},
#     {"item_id": 172, "title": "Empire Strikes Back", "score": 0.8914}
#   ],
#   "model_type": "node2vec",
#   "generated_at": "2025-01-15T14:30:00",
#   "cached": false
# }

# 유사 사용자 조회 테스트
curl http://localhost:8000/recommend/similar-users/1?top_k=5