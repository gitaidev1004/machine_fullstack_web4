"""
FastAPI 요청/응답 스키마 (Pydantic)
파일: api/schemas/mlops_schema.py
"""

from pydantic import BaseModel, Field
from typing import Optional, List


class HousingInput(BaseModel):
    """주택 가격 예측 요청 스키마"""

    MedInc:    float = Field(..., ge=0,       description='중간 소득 (만 달러)')
    HouseAge:  float = Field(..., ge=0,       description='주택 연령 (년)')
    AveRooms:  float = Field(..., ge=1,       description='평균 방 수')
    AveBedrms: float = Field(..., ge=0,       description='평균 침실 수')
    Population: float = Field(..., ge=1,      description='블록 그룹 인구')
    AveOccup:  float = Field(..., ge=1,       description='평균 거주자 수')
    Latitude:  float = Field(..., ge=32.0, le=42.0,    description='위도')
    Longitude: float = Field(..., ge=-125.0, le=-114.0, description='경도')
    model_version: Optional[str] = Field(
        default='Production',
        description='사용할 모델 버전 (Production, Staging, 1, 2, ...)',
    )

    class Config:
        json_schema_extra = {
            'example': {
                'MedInc':     8.3252,
                'HouseAge':   41.0,
                'AveRooms':   6.984,
                'AveBedrms':  1.024,
                'Population': 322.0,
                'AveOccup':   2.555,
                'Latitude':   37.88,
                'Longitude':  -122.23,
                'model_version': 'Production',
            }
        }


class HousingOutput(BaseModel):
    """주택 가격 예측 응답 스키마"""
    prediction:    float
    model_version: str
    model_name:    str
    message:       str


class ModelVersionInfo(BaseModel):
    """모델 버전 정보"""
    version: str
    stage:   str
    run_id:  str


class VersionsResponse(BaseModel):
    """버전 목록 응답"""
    versions: List[ModelVersionInfo]


class ReloadResponse(BaseModel):
    """모델 재로드 응답"""
    status:  str
    message: str


class HealthResponse(BaseModel):
    """헬스체크 응답"""
    status:          str
    loaded_versions: List[str]
