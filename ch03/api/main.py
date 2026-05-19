"""
api/main.py
FastAPI 애플리케이션 진입점
고객 세분화 및 마케팅 자동화 REST API 서버

실행 방법:
    uvicorn api.main:app --reload --host 0.0.0.0 --port 8000

접속 주소:
    Swagger UI : http://localhost:8000/docs
    ReDoc      : http://localhost:8000/redoc
    Health     : http://localhost:8000/health
"""

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
import uvicorn
import os

from api.routers.customer_router import router as customer_router


# ── FastAPI 앱 생성
app = FastAPI(
    title='고객 세분화 및 마케팅 자동화 API',
    description=(
        '## AI 머신러닝 풀스택 웹 서비스 개발 — 3장 실습 API\n\n'
        '### 주요 기능\n'
        '- **RFM 기반 고객 세그먼트 예측**: K-Means 군집화 모델로 고객을 분류합니다.\n'
        '- **배치 예측**: 최대 500명의 고객을 한 번에 예측합니다.\n'
        '- **세그먼트 현황 조회**: DB에 저장된 세그먼트 통계를 반환합니다.\n'
        '- **세그먼트별 고객 목록**: 특정 그룹의 고객을 조회합니다.\n\n'
        '### 세그먼트 종류\n'
        '| 세그먼트 | 특징 |\n'
        '|----------|------|\n'
        '| Champions | 최근 구매, 고빈도, 고액 — 최고 가치 고객 |\n'
        '| Loyal Customers | 고빈도 충성 고객 |\n'
        '| At Risk | 과거 고가치이나 최근 이탈 위험 |\n'
        '| New Customers | 최근 첫 구매 고객 |\n'
        '| Hibernating | 장기 미구매 고객 |\n'
        '| Big Spenders | 드물지만 고액 구매 |\n'
        '| Promising | 성장 가능성 있는 고객 |\n'
    ),
    version='1.0.0',
    contact={
        'name': 'AI 머신러닝 풀스택 개발 교재',
        'url': 'https://github.com/your-org/ml-fullstack',
    },
    license_info={
        'name': 'MIT License',
    },
)

# ── CORS 미들웨어 설정
# 프로덕션 환경에서는 allow_origins를 실제 도메인으로 제한하세요
app.add_middleware(
    CORSMiddleware,
    allow_origins=['*'],     # 개발 환경 설정 (프로덕션에서는 변경 필요)
    allow_credentials=True,
    allow_methods=['*'],
    allow_headers=['*'],
)

# ── 라우터 등록
app.include_router(customer_router, prefix='/api/v1')


# ── 이벤트 핸들러
@app.on_event('startup')
async def startup_event():
    """서버 시작 시 실행 — 모델 사전 로드"""
    try:
        from service.ml_segmentation_service import KM_MODEL, LABEL_MAP
        if KM_MODEL is not None:
            print(f'[startup] K-Means 모델 로드 완료 '
                  f'(K={KM_MODEL.n_clusters})')
            print(f'[startup] 세그먼트: {list(LABEL_MAP.values())}')
        else:
            print('[startup] 경고: K-Means 모델 없음 — '
                  'model/clustering/kmeans_model.py 를 먼저 실행하세요.')
    except Exception as e:
        print(f'[startup] 모델 로드 확인 중 오류: {e}')


@app.on_event('shutdown')
async def shutdown_event():
    """서버 종료 시 실행"""
    print('[shutdown] 서비스 종료')


# ── 기본 엔드포인트
@app.get('/', include_in_schema=False)
async def root():
    return {
        'message': '고객 세분화 API 서버가 실행 중입니다.',
        'docs':    'http://localhost:8000/docs',
        'version': '1.0.0',
    }


@app.get(
    '/health',
    tags=['시스템'],
    summary='서비스 상태 확인',
    response_model=dict,
)
async def health_check():
    """서비스의 현재 상태와 모델 정보를 반환합니다."""
    from service.ml_segmentation_service import KM_MODEL, LABEL_MAP

    model_status = 'loaded' if KM_MODEL is not None else 'not_loaded'
    n_clusters   = KM_MODEL.n_clusters if KM_MODEL is not None else None
    segments     = list(LABEL_MAP.values()) if LABEL_MAP else []

    return JSONResponse(content={
        'status':    'ok',
        'version':   '1.0.0',
        'model': {
            'status':     model_status,
            'n_clusters': n_clusters,
            'segments':   segments,
        },
    })


# ── 직접 실행
if __name__ == '__main__':
    uvicorn.run(
        'api.main:app',
        host='0.0.0.0',
        port=8000,
        reload=True,
        log_level='info',
    )
