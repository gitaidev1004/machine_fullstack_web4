"""
api/schemas/customer_schema.py
고객 세분화 API의 Pydantic 입출력 스키마 정의
"""

from pydantic import BaseModel, Field
from typing import Optional
from datetime import datetime


# ── 입력 스키마 ──────────────────────────────────────────────

class RFMInput(BaseModel):
    """RFM 기반 세그먼트 예측 입력 스키마"""

    recency: int = Field(
        ...,
        ge=0,
        le=3650,
        description='마지막 구매 후 경과 일수 (0~3650일). '
                    '값이 낮을수록 최근에 구매한 고객입니다.',
        example=15,
    )
    frequency: int = Field(
        ...,
        ge=1,
        le=1000,
        description='기간 내 총 구매 횟수 (1~1000회). '
                    '값이 높을수록 자주 구매하는 고객입니다.',
        example=12,
    )
    monetary: float = Field(
        ...,
        ge=0.0,
        le=1_000_000.0,
        description='기간 내 총 구매 금액 (0~1,000,000). '
                    '값이 높을수록 고가치 고객입니다.',
        example=4500.0,
    )

    class Config:
        json_schema_extra = {
            'example': {
                'recency':   15,
                'frequency': 12,
                'monetary':  4500.0,
            }
        }


class BatchRFMInput(BaseModel):
    """복수 고객 배치 예측 입력 스키마"""
    customers: list[RFMInput] = Field(
        ...,
        min_length=1,
        max_length=500,
        description='최대 500명의 RFM 입력 목록',
    )


# ── 출력 스키마 ──────────────────────────────────────────────

class RFMSummary(BaseModel):
    """RFM 값 요약"""
    recency:   int
    frequency: int
    monetary:  float


class SegmentResult(BaseModel):
    """단일 고객 세그먼트 예측 결과"""
    customer_id:    Optional[str]  = Field(None, description='고객 ID (없으면 null)')
    cluster_id:     int            = Field(..., description='군집 번호 (0~K-1)')
    segment_name:   str            = Field(..., description='세그먼트 이름')
    confidence:     float          = Field(..., description='군집 소속 신뢰도 (0~1)')
    recommendation: str            = Field(..., description='맞춤 마케팅 전략')
    rfm_summary:    RFMSummary     = Field(..., description='입력 RFM 값 요약')


class SegmentSummaryItem(BaseModel):
    """세그먼트별 현황 요약 아이템"""
    segment_name:   str
    customer_count: int
    avg_recency:    float
    avg_frequency:  float
    avg_monetary:   float


class CustomerInfo(BaseModel):
    """고객 세그먼트 정보"""
    customer_id:   str
    segment_name:  str
    cluster_id:    int
    recency:       int
    frequency:     int
    monetary:      float
    created_at:    Optional[datetime] = None


class HealthResponse(BaseModel):
    """서비스 상태 확인 응답"""
    status:    str  = Field(..., example='ok')
    version:   str  = Field(..., example='1.0.0')
    model_k:   Optional[int]  = Field(None, description='K-Means 군집 수')
    n_segments: Optional[int] = Field(None, description='세그먼트 수')
