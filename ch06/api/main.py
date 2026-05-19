"""
api/main.py
FastAPI 애플리케이션 진입점
벡터 검색 기반 AI 추천 서비스
"""
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from api.routers import vector_search
from service.vector_search_service import get_model

app = FastAPI(
    title="벡터 검색 기반 AI 추천 API",
    description=(
        "pgvector + Sentence Transformer 기반 시맨틱 검색 서비스.\n\n"
        "## 주요 엔드포인트\n"
        "- **POST /api/v1/search/news** — 뉴스 시맨틱 검색\n"
        "- **POST /api/v1/search/products** — 유사 상품 검색\n"
        "- **POST /api/v1/search/recommend** — 상품 ID 기반 추천\n"
        "- **POST /api/v1/search/hybrid** — 하이브리드 검색 (키워드+벡터)\n"
        "- **POST /api/v1/search/rag** — RAG 기반 질의응답\n"
        "- **GET  /api/v1/search/health** — 서비스 헬스체크\n"
    ),
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
    openapi_url="/openapi.json",
)

# ── CORS 설정 (프론트엔드 연동 허용)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],       # 운영 환경에서는 허용 도메인을 명시하세요
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── 라우터 등록
app.include_router(vector_search.router, prefix="/api/v1")


# ──────────────────────────────────────────────
#  라이프사이클 이벤트
# ──────────────────────────────────────────────
@app.on_event("startup")
async def startup_event():
    """
    서버 시작 시 임베딩 모델을 사전 로드(Eager Loading).
    첫 번째 API 요청에서 발생하는 모델 로드 지연을 방지합니다.
    """
    print("[Startup] 임베딩 모델 사전 로드 시작...")
    model = get_model()
    dim = model.get_sentence_embedding_dimension()
    print(f"[Startup] 준비 완료. 임베딩 차원: {dim}")
    print("[Startup] 서버가 요청을 받을 준비가 됐습니다.")
    print("[Startup] Swagger UI: http://localhost:8000/docs")


@app.on_event("shutdown")
async def shutdown_event():
    """서버 종료 시 정리 작업."""
    print("[Shutdown] 서버가 종료됩니다.")


# ──────────────────────────────────────────────
#  루트 엔드포인트
# ──────────────────────────────────────────────
@app.get("/", summary="서비스 정보", tags=["서비스"])
async def root():
    """서비스 정보 및 주요 엔드포인트 안내를 반환합니다."""
    return {
        "service":     "벡터 검색 기반 AI 추천 서비스",
        "version":     "1.0.0",
        "description": "pgvector + Sentence Transformer 기반 시맨틱 검색",
        "docs":        "/docs",
        "endpoints": {
            "news_search":     "POST /api/v1/search/news",
            "product_search":  "POST /api/v1/search/products",
            "recommend":       "POST /api/v1/search/recommend",
            "hybrid_search":   "POST /api/v1/search/hybrid",
            "rag":             "POST /api/v1/search/rag",
            "health":          "GET  /api/v1/search/health",
        },
    }


# ──────────────────────────────────────────────
#  전역 예외 핸들러
# ──────────────────────────────────────────────
@app.exception_handler(Exception)
async def global_exception_handler(request, exc):
    return JSONResponse(
        status_code=500,
        content={"detail": f"서버 내부 오류: {str(exc)}"},
    )


# ── 직접 실행 (개발용)
if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "api.main:app",
        host="0.0.0.0",
        port=8000,
        reload=True,
        log_level="info",
    )
