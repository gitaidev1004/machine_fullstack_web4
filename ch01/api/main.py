"""
api/main.py
1장 1.5절 (4)-⑤ API 배포 — FastAPI 앱 진입점

실행: uvicorn api.main:app --reload --host 0.0.0.0 --port 8000
Swagger UI: http://localhost:8000/docs
"""
import os
import joblib
import numpy as np
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from api.routers import predict

# ── FastAPI 앱 생성
app = FastAPI(
    title="1장 ML 예측 서비스 API",
    description=(
        "AI 머신러닝 풀 스택 웹 서비스 개발 — 1장 실습 API\n\n"
        "## 제공 엔드포인트\n"
        "- **GET  /api/v1/health** — 서비스 상태 확인\n"
        "- **POST /api/v1/predict** — 범용 단일 예측\n"
        "- **POST /api/v1/student/predict** — 학생 합격 단일 예측\n"
        "- **POST /api/v1/student/batch** — 학생 합격 배치 예측\n"
    ),
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
)

# ── CORS 설정 (웹 프론트엔드 연동 허용)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],       # 운영 환경에서는 특정 도메인만 허용
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── 라우터 등록
app.include_router(predict.router, prefix="/api/v1")


# ──────────────────────────────────────────────
#  서버 시작 시 모델 사전 로드 (Eager Loading)
# ──────────────────────────────────────────────
@app.on_event("startup")
async def startup_event():
    """
    서버 시작 시 모델을 미리 메모리에 로드합니다.
    이렇게 하면 첫 번째 API 요청에서 모델 로드 지연이 발생하지 않습니다.
    """
    print("[Startup] 1장 ML 예측 서비스 초기화 중...")

    # 학생 모델 사전 로드 시도
    student_path = "model/saved/student_pipe.joblib"
    if os.path.exists(student_path):
        try:
            model = joblib.load(student_path)
            print(f"[Startup] 학생 모델 로드 완료: {type(model).__name__}")
        except Exception as e:
            print(f"[Startup] 학생 모델 로드 실패: {e}")
    else:
        print(f"[Startup] ⚠ 학생 모델 없음: {student_path}")
        print("[Startup]   notebooks/09_model_flow.py를 먼저 실행하세요.")

    print("[Startup] ✅ 서버 준비 완료!")
    print("[Startup] Swagger UI: http://localhost:8000/docs")


@app.on_event("shutdown")
async def shutdown_event():
    print("[Shutdown] 서버가 종료됩니다.")


# ──────────────────────────────────────────────
#  루트 엔드포인트
# ──────────────────────────────────────────────
@app.get("/", summary="서비스 정보", tags=["서비스"])
async def root():
    """서비스 기본 정보를 반환합니다."""
    return {
        "service":     "1장 ML 예측 서비스",
        "version":     "1.0.0",
        "description": "AI 머신러닝 풀 스택 웹 서비스 개발 1장 실습 API",
        "docs":        "http://localhost:8000/docs",
        "endpoints": {
            "health":          "GET  /api/v1/health",
            "predict":         "POST /api/v1/predict",
            "student_predict": "POST /api/v1/student/predict",
            "student_batch":   "POST /api/v1/student/batch",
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
