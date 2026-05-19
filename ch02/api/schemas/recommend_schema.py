from pydantic import BaseModel, Field
from typing import List, Optional
from datetime import datetime

class RecommendRequest(BaseModel):
    user_id:    int   = Field(..., gt=0, description='추천 대상 사용자 ID')
    top_k:      int   = Field(10, ge=1, le=50, description='추천 상품 수 (최대 50)')
    model_type: str   = Field('node2vec',
                              pattern='^(node2vec|gcn)$',
                              description='추천 모델 종류')

    class Config:
        json_schema_extra = {
            'example': {'user_id': 1, 'top_k': 10, 'model_type': 'node2vec'}
        }


class RecommendedItem(BaseModel):
    item_id:  int
    title:    Optional[str] = None
    category: Optional[str] = None
    score:    float = Field(..., description='추천 점수 (유사도 또는 예측 평점)')


class RecommendResponse(BaseModel):
    user_id:          int
    recommendations:  List[RecommendedItem]
    model_type:       str
    generated_at:     datetime
    cached:           bool = False


class SimilarUsersResponse(BaseModel):
    user_id:       int
    similar_users: List[dict]  # [{user_id, similarity}]
    model_type:    str