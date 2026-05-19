from fastapi import APIRouter, HTTPException, Path, Query
from pydantic import BaseModel, Field
from typing import List, Optional
from service.movie_service import (
    recommend_movies_for_user, find_similar_movies)

router = APIRouter(prefix='/movies', tags=['영화 추천'])


class MovieItem(BaseModel):
    item_id: int
    title:   str
    genres:  Optional[str] = None
    score:   float


class UserRecommendResponse(BaseModel):
    user_id:         int
    recommendations: List[MovieItem]
    count:           int


@router.get('/recommend/{user_id}',
            response_model=UserRecommendResponse,
            summary='사용자 맞춤 영화 추천')
async def get_user_recommendations(
    user_id: int = Path(..., gt=0, description='사용자 ID'),
    top_k:   int = Query(10, ge=1, le=50, description='추천 개수')
):
    """
    Node2Vec 임베딩 기반 협업 필터링으로 영화를 추천합니다.
    사용자가 시청하지 않은 영화 중 유사도가 높은 순서로 반환합니다.
    """
    recs = recommend_movies_for_user(user_id, top_k=top_k)
    if recs is None:
        raise HTTPException(
            status_code=404,
            detail=f'user_id={user_id} 를 찾을 수 없습니다.'
        )
    return UserRecommendResponse(
        user_id=user_id,
        recommendations=[MovieItem(**r) for r in recs],
        count=len(recs)
    )


@router.get('/similar/{item_id}',
            summary='유사 영화 검색')
async def get_similar_movies(
    item_id: int = Path(..., gt=0, description='영화 ID'),
    top_k:   int = Query(5, ge=1, le=20)
):
    """입력한 영화와 임베딩 유사도가 높은 영화를 반환합니다."""
    similar = find_similar_movies(item_id, top_k=top_k)
    if not similar:
        raise HTTPException(status_code=404,
            detail=f'item_id={item_id} 에 대한 유사 영화 없음')
    return {'item_id': item_id, 'similar_movies': similar}


@router.get('/health')
async def health_check():
    return {'status': 'ok', 'service': '영화 추천 API v1.0'}
# 1. DB 스키마 생성
psql -U mluser -d mldb -f db/schema_movie.sql

# 2. 데이터 적재
python db/load_movie_data.py
# 출력: 사용자 943명 적재 / 영화 1682편 적재 / 평점 55,375개 적재 완료

# 3. Node2Vec 모델 학습 (약 3~5분 소요)
python model/node2vec_movie.py
# 출력: 그래프: 노드 2625, 엣지 55375
#        임베딩 2625개 저장 완료 (DB + 파일)

# 4. FastAPI 서버 실행
uvicorn api.main:app --reload --port 8000

# 5. 사용자 추천 테스트
curl http://localhost:8000/movies/recommend/1?top_k=5

# 예상 응답
# {
#   "user_id": 1,
#   "recommendations": [
#     {"item_id": 50,  "title": "Star Wars (1977)", "score": 0.9421},
#     {"item_id": 172, "title": "Empire Strikes Back, The (1980)", "score": 0.9187},
#     {"item_id": 181, "title": "Return of the Jedi (1983)", "score": 0.8963}
#   ],
#   "count": 5
# }

# 6. 유사 영화 테스트
curl http://localhost:8000/movies/similar/50?top_k=3
# 예상: Star Wars와 유사한 SF/Action 영화 반환