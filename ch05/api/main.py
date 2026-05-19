"""
FastAPI 애플리케이션 진입점
파일: api/main.py

실행 방법:
    uvicorn api.main:app --reload --host 0.0.0.0 --port 8000

Swagger UI:  http://localhost:8000/docs
ReDoc:       http://localhost:8000/redoc
"""

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from api.routers import mlops_predict

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s [%(levelname)s] %(name)s: %(message)s',
)
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """서버 시작/종료 시 실행되는 라이프사이클 이벤트"""
    # 시작 시 Production 모델 미리 로드 (첫 요청 지연 방지)
    logger.info('서버 시작: Production 모델 로드 중...')
    try:
        from service.model_loader import registry
        model = registry.load_model('Production')
        logger.info(f'Production 모델 로드 완료: {type(model).__name__}')
    except Exception as e:
        logger.warning(f'Production 모델 로드 실패 (서비스는 계속): {e}')

    yield  # 애플리케이션 실행

    # 종료 시 정리 작업
    logger.info('서버 종료')


app = FastAPI(
    title='MLOps 모델 버전 관리 API',
    description=(
        'MLflow 기반 모델 레지스트리와 연동된 다중 버전 예측 REST API.\n\n'
        '- **Production / Staging** 버전 선택 가능\n'
        '- **런타임 모델 재로드** 지원 (서버 재시작 불필요)\n'
        '- **예측 이력** PostgreSQL 자동 로깅\n'
    ),
    version='1.0.0',
    lifespan=lifespan,
)

# CORS 설정 (프론트엔드 연동 허용)
app.add_middleware(
    CORSMiddleware,
    allow_origins=['*'],
    allow_credentials=True,
    allow_methods=['*'],
    allow_headers=['*'],
)

# 라우터 등록
app.include_router(mlops_predict.router)


@app.get('/', summary='API 루트')
async def root():
    return {
        'service': 'MLOps 모델 버전 관리 API',
        'version': '1.0.0',
        'docs':    '/docs',
    }
