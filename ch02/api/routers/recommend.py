from fastapi import APIRouter, HTTPException, Query
from datetime import datetime
from api.schemas.recommend_schema import (
    RecommendRequest, RecommendResponse, RecommendedItem,
    SimilarUsersResponse
)
from service.graph_service import get_recommendations, get_similar_users
from db.connection import get_db_connection

router = APIRouter(prefix='/recommend', tags=['추천 시스템'])


@router.post('/', response_model=RecommendResponse,
             summary='사용자 맞춤 추천')
async def recommend_items(req: RecommendRequest):
    """
    사용자 ID와 추천 모델 종류를 입력받아 상위 K개 상품을 추천합니다.
    - node2vec: 그래프 임베딩 기반 협업 필터링
    - gcn: Graph Convolutional Network 기반 추천
    """
    try:
        recs = get_recommendations(
            user_id=req.user_id,
            model_ver=req.model_type,
            top_k=req.top_k
        )
        if not recs:
            raise HTTPException(
                status_code=404,
                detail=f'user_id={req.user_id}에 대한 추천 결과 없음'
            )

        # 상품 상세 정보 조회
        item_ids = [r[0] for r in recs]
        with get_db_connection() as conn:
            cur = conn.cursor()
            placeholders = ','.join(['%s'] * len(item_ids))
            cur.execute(f'''
                SELECT item_id, title, category FROM items
                WHERE item_id IN ({placeholders})
            ''', item_ids)
            item_info = {r[0]: r for r in cur.fetchall()}

        recommended = []
        for item_id, score in recs:
            info = item_info.get(item_id, (item_id, None, None))
            recommended.append(RecommendedItem(
                item_id=item_id,
                title=info[1],
                category=info[2],
                score=round(score, 4)
            ))

        return RecommendResponse(
            user_id=req.user_id,
            recommendations=recommended,
            model_type=req.model_type,
            generated_at=datetime.now()
        )

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.get('/similar-users/{user_id}',
            response_model=SimilarUsersResponse,
            summary='유사 사용자 조회')
async def find_similar_users(
    user_id:    int,
    top_k:      int   = Query(10, ge=1, le=50),
    model_type: str   = Query('node2vec', pattern='^(node2vec|gcn)$')
):
    """특정 사용자와 가장 유사한 취향의 사용자 목록 반환"""
    similar = get_similar_users(user_id, model_type, top_k)
    return SimilarUsersResponse(
        user_id=user_id,
        similar_users=[
            {'user_id': uid, 'similarity': round(sim, 4)}
            for uid, sim in similar
        ],
        model_type=model_type
    )