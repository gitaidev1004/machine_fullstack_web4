"""
api/routers/vector_search.py
벡터 유사도 검색 및 추천 FastAPI 라우터
"""
from fastapi import APIRouter, HTTPException
from api.schemas.vector_schema import (
    NewsSearchRequest,
    ProductSearchRequest,
    RecommendRequest,
    HybridSearchRequest,
    RAGRequest,
    NewsSearchResponse,
    ProductSearchResponse,
    HybridSearchResponse,
    RAGResponse,
    HealthResponse,
)
from service.vector_search_service import (
    search_news,
    search_products,
    get_product_recommendations,
    get_model,
)
from service.hybrid_search import hybrid_search
from service.rag_service import rag_answer

router = APIRouter(prefix="/search", tags=["벡터 유사도 검색"])


# ──────────────────────────────────────────────
#  헬스체크
# ──────────────────────────────────────────────
@router.get(
    "/health",
    response_model=HealthResponse,
    summary="서비스 상태 확인",
)
async def health_check():
    """임베딩 모델 로드 상태 및 서비스 버전을 반환합니다."""
    try:
        model = get_model()
        dim = model.get_sentence_embedding_dimension()
        return HealthResponse(
            status="ok",
            version="1.0.0",
            model_loaded=True,
            embedding_dim=dim,
        )
    except Exception as e:
        return HealthResponse(
            status="error",
            version="1.0.0",
            model_loaded=False,
            embedding_dim=None,
        )


# ──────────────────────────────────────────────
#  뉴스 검색
# ──────────────────────────────────────────────
@router.post(
    "/news",
    response_model=NewsSearchResponse,
    summary="뉴스 시맨틱 검색",
    description=(
        "쿼리 텍스트와 의미적으로 유사한 뉴스 기사를 반환합니다. "
        "키워드가 일치하지 않아도 의미가 유사한 기사를 찾습니다."
    ),
)
async def news_search(req: NewsSearchRequest):
    try:
        results = search_news(
            query=req.query,
            top_k=req.top_k,
            category=req.category,
        )
        return NewsSearchResponse(
            query=req.query,
            results=results,
            total=len(results),
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# ──────────────────────────────────────────────
#  상품 검색
# ──────────────────────────────────────────────
@router.post(
    "/products",
    response_model=ProductSearchResponse,
    summary="유사 상품 검색",
    description="쿼리 텍스트와 의미적으로 유사한 상품을 검색합니다.",
)
async def product_search(req: ProductSearchRequest):
    try:
        results = search_products(req.query, req.top_k)
        return ProductSearchResponse(
            query=req.query,
            results=results,
            total=len(results),
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# ──────────────────────────────────────────────
#  상품 추천
# ──────────────────────────────────────────────
@router.post(
    "/recommend",
    response_model=ProductSearchResponse,
    summary="유사 상품 추천",
    description="특정 상품 ID를 기반으로 유사한 상품을 추천합니다.",
)
async def recommend_products(req: RecommendRequest):
    try:
        results = get_product_recommendations(
            product_id=req.product_id,
            top_k=req.top_k,
        )
        if not results:
            raise HTTPException(
                status_code=404,
                detail=f"상품 ID {req.product_id}를 찾을 수 없습니다.",
            )
        return ProductSearchResponse(
            query=f"product_id:{req.product_id}",
            results=results,
            total=len(results),
        )
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# ──────────────────────────────────────────────
#  하이브리드 검색
# ──────────────────────────────────────────────
@router.post(
    "/hybrid",
    response_model=HybridSearchResponse,
    summary="하이브리드 검색 (키워드 + 벡터)",
    description=(
        "PostgreSQL FTS(키워드)와 벡터 유사도를 RRF로 결합한 하이브리드 검색입니다. "
        "alpha=0.5이면 두 방식을 균등하게 결합합니다."
    ),
)
async def hybrid_news_search(req: HybridSearchRequest):
    try:
        results = hybrid_search(
            query=req.query,
            top_k=req.top_k,
            alpha=req.alpha,
        )
        return HybridSearchResponse(
            query=req.query,
            alpha=req.alpha,
            results=results,
            total=len(results),
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# ──────────────────────────────────────────────
#  RAG 질의응답
# ──────────────────────────────────────────────
@router.post(
    "/rag",
    response_model=RAGResponse,
    summary="RAG 기반 질의응답",
    description=(
        "벡터 DB에서 관련 문서를 검색한 뒤 LLM으로 답변을 생성합니다. "
        "OPENAI_API_KEY 환경 변수 설정이 필요합니다."
    ),
)
async def rag_qa(req: RAGRequest):
    try:
        result = rag_answer(
            question=req.question,
            top_k=req.top_k,
            search_type=req.search_type,
        )
        return RAGResponse(**result)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
