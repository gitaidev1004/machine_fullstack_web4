"""
api/schemas/vector_schema.py
FastAPI 요청/응답 Pydantic 스키마 정의
"""
from pydantic import BaseModel, Field
from typing import List, Optional


# ──────────────────────────────────────────────
#  요청 스키마
# ──────────────────────────────────────────────
class NewsSearchRequest(BaseModel):
    query: str = Field(
        ..., min_length=1, max_length=500, description="검색 쿼리 텍스트"
    )
    top_k: int = Field(default=5, ge=1, le=20, description="반환할 결과 수")
    category: Optional[str] = Field(default=None, description="카테고리 필터")

    class Config:
        json_schema_extra = {
            "example": {
                "query": "AI 반도체 신기술",
                "top_k": 5,
                "category": "기술",
            }
        }


class ProductSearchRequest(BaseModel):
    query: str = Field(
        ..., min_length=1, max_length=500, description="검색 쿼리 텍스트"
    )
    top_k: int = Field(default=5, ge=1, le=20, description="반환할 결과 수")

    class Config:
        json_schema_extra = {
            "example": {
                "query": "무선 노이즈 캔슬링 이어폰",
                "top_k": 5,
            }
        }


class RecommendRequest(BaseModel):
    product_id: int = Field(..., gt=0, description="기준 상품 ID")
    top_k: int = Field(default=5, ge=1, le=20, description="추천할 상품 수")

    class Config:
        json_schema_extra = {
            "example": {"product_id": 1, "top_k": 5}
        }


class HybridSearchRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=500)
    top_k: int = Field(default=5, ge=1, le=20)
    alpha: float = Field(
        default=0.5, ge=0.0, le=1.0,
        description="벡터 검색 가중치 (0=키워드만, 1=벡터만)",
    )

    class Config:
        json_schema_extra = {
            "example": {"query": "AI 반도체", "top_k": 5, "alpha": 0.5}
        }


class RAGRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=500, description="질문 텍스트")
    top_k: int = Field(default=3, ge=1, le=10, description="참조할 문서 수")
    search_type: str = Field(
        default="news",
        description="검색 대상 ('news' 또는 'product')",
    )

    class Config:
        json_schema_extra = {
            "example": {
                "question": "최근 AI 반도체 기술 동향은?",
                "top_k": 3,
                "search_type": "news",
            }
        }


# ──────────────────────────────────────────────
#  응답 스키마
# ──────────────────────────────────────────────
class NewsResult(BaseModel):
    id: int
    title: str
    content: str
    category: Optional[str]
    similarity: float


class ProductResult(BaseModel):
    id: int
    name: str
    description: Optional[str]
    category: Optional[str]
    similarity: float


class NewsSearchResponse(BaseModel):
    query: str
    results: List[NewsResult]
    total: int


class ProductSearchResponse(BaseModel):
    query: str
    results: List[ProductResult]
    total: int


class HybridSearchResponse(BaseModel):
    query: str
    alpha: float
    results: List[NewsResult]
    total: int


class RAGSource(BaseModel):
    title: Optional[str] = None
    name: Optional[str] = None
    category: Optional[str] = None
    similarity: float


class RAGResponse(BaseModel):
    question: str
    answer: str
    sources: List[RAGSource]
    model_used: Optional[str]


class HealthResponse(BaseModel):
    status: str
    version: str
    model_loaded: bool
    embedding_dim: Optional[int]
