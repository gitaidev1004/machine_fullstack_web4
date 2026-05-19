"""
FastAPI 멀티 버전 모델 예측 라우터
파일: api/routers/mlops_predict.py
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(__file__))))

from fastapi import APIRouter, HTTPException, BackgroundTasks
from api.schemas.mlops_schema import (
    HousingInput, HousingOutput,
    VersionsResponse, ReloadResponse, HealthResponse,
)
from service.model_loader import registry
from db.connection import get_db_connection
import numpy as np
import json
import logging

logger = logging.getLogger(__name__)

router = APIRouter(prefix='/mlops', tags=['MLOps 예측 API'])

FEATURE_COLS = [
    'MedInc', 'HouseAge', 'AveRooms', 'AveBedrms',
    'Population', 'AveOccup', 'Latitude', 'Longitude',
]


def _log_prediction(input_data: dict, prediction: float, model_version: str):
    """
    예측 결과를 백그라운드에서 PostgreSQL prediction_log 테이블에 기록합니다.
    로그 저장 실패가 예측 서비스를 중단시키지 않도록 예외를 처리합니다.
    """
    try:
        with get_db_connection() as conn:
            cur = conn.cursor()
            cur.execute(
                '''
                INSERT INTO prediction_log (input_json, prediction, model_ver)
                VALUES (%s, %s, %s)
                ''',
                (json.dumps(input_data), prediction, model_version),
            )
            conn.commit()
    except Exception as e:
        logger.warning(f'예측 로그 저장 실패 (서비스 영향 없음): {e}')


@router.post(
    '/predict',
    response_model=HousingOutput,
    summary='주택 가격 예측 (버전 선택 가능)',
    description='MLflow 레지스트리의 특정 버전 모델로 주택 가격을 예측합니다.',
)
async def predict_housing(data: HousingInput, background: BackgroundTasks):
    try:
        # 1. 요청된 버전의 모델 로드 (캐시 활용)
        model = registry.load_model(data.model_version)

        # 2. 입력 데이터를 2D 배열로 변환
        X = np.array([[
            data.MedInc, data.HouseAge, data.AveRooms,
            data.AveBedrms, data.Population, data.AveOccup,
            data.Latitude, data.Longitude,
        ]])

        # 3. 예측 실행
        pred = float(model.predict(X)[0])

        # 4. 백그라운드 로깅 (응답 지연 없이 DB에 기록)
        background.add_task(
            _log_prediction,
            data.model_dump(exclude={'model_version'}),
            pred,
            data.model_version,
        )

        return HousingOutput(
            prediction=round(pred, 4),
            model_version=data.model_version,
            model_name='HousingPricePredictor',
            message=f'예측 주택 가격: ${pred * 100_000:,.0f}',
        )

    except Exception as e:
        logger.error(f'예측 오류: {e}', exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


@router.get(
    '/versions',
    response_model=VersionsResponse,
    summary='사용 가능한 모델 버전 조회',
)
async def get_versions():
    """MLflow 레지스트리에 등록된 모든 모델 버전과 상태를 반환합니다."""
    return VersionsResponse(versions=registry.get_available_versions())


@router.post(
    '/reload',
    response_model=ReloadResponse,
    summary='Production 모델 런타임 재로드',
)
async def reload_model():
    """
    서버 재시작 없이 최신 Production 모델로 핫 리로드합니다.
    새 모델이 레지스트리에 승격된 직후 호출하면 즉시 적용됩니다.
    """
    try:
        registry.reload_production()
        return ReloadResponse(status='ok', message='Production 모델 재로드 완료')
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.get(
    '/health',
    response_model=HealthResponse,
    summary='서비스 상태 확인',
)
async def health():
    """현재 로드된 모델 버전 목록과 서비스 상태를 반환합니다."""
    return HealthResponse(
        status='ok',
        loaded_versions=registry.loaded_versions,
    )
