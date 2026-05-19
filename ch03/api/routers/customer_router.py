"""
api/routers/customer_router.py
고객 세분화 관련 FastAPI 라우터
- POST /customer/predict         : RFM → 세그먼트 예측
- POST /customer/predict/batch   : 복수 고객 배치 예측
- GET  /customer/segments/summary: 세그먼트 현황 요약
- GET  /customer/segments/{name}/customers: 세그먼트별 고객 목록
"""

from fastapi import APIRouter, HTTPException, Query
from typing import List, Optional

from api.schemas.customer_schema import (
    RFMInput,
    BatchRFMInput,
    SegmentResult,
    SegmentSummaryItem,
    CustomerInfo,
)
from service.ml_segmentation_service import predict_segment, predict_batch

router = APIRouter(prefix='/customer', tags=['고객 세분화'])


# ── 1. 단일 고객 세그먼트 예측 ──────────────────────────────

@router.post(
    '/predict',
    response_model=SegmentResult,
    summary='RFM 기반 고객 세그먼트 예측',
    description=(
        'RFM(Recency, Frequency, Monetary) 값을 입력받아 '
        '고객 세그먼트와 맞춤형 마케팅 전략을 반환합니다.\n\n'
        '- **recency**: 마지막 구매 후 경과 일수 (낮을수록 최근)\n'
        '- **frequency**: 기간 내 총 구매 횟수\n'
        '- **monetary**: 기간 내 총 구매 금액\n\n'
        '**세그먼트 종류**: Champions, Loyal Customers, At Risk, '
        'New Customers, Big Spenders, Promising, Hibernating'
    ),
)
async def predict_customer_segment(data: RFMInput) -> SegmentResult:
    """
    단일 고객의 RFM 값으로 세그먼트를 예측합니다.
    """
    try:
        result = predict_segment(
            recency   = data.recency,
            frequency = data.frequency,
            monetary  = data.monetary,
        )
        result['customer_id'] = None
        return result
    except RuntimeError as e:
        raise HTTPException(status_code=503, detail=str(e))
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f'예측 중 오류가 발생했습니다: {str(e)}',
        )


# ── 2. 배치 예측 ─────────────────────────────────────────────

@router.post(
    '/predict/batch',
    response_model=List[SegmentResult],
    summary='복수 고객 배치 세그먼트 예측',
    description='최대 500명의 고객 RFM을 한 번에 예측합니다.',
)
async def predict_customers_batch(data: BatchRFMInput) -> List[SegmentResult]:
    """
    여러 고객의 RFM 값을 배치로 세그먼트 예측합니다.
    """
    try:
        rfm_list = [
            {'recency': c.recency, 'frequency': c.frequency,
             'monetary': c.monetary}
            for c in data.customers
        ]
        results = predict_batch(rfm_list)
        for r in results:
            r['customer_id'] = None
        return results
    except RuntimeError as e:
        raise HTTPException(status_code=503, detail=str(e))
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f'배치 예측 중 오류: {str(e)}',
        )


# ── 3. 세그먼트 현황 요약 ────────────────────────────────────

@router.get(
    '/segments/summary',
    response_model=List[SegmentSummaryItem],
    summary='세그먼트별 현황 요약 조회',
    description=(
        '전체 고객의 세그먼트별 인원 수와 RFM 평균을 반환합니다. '
        'snapshot_date를 지정하지 않으면 가장 최신 기준 날짜를 사용합니다.'
    ),
)
async def get_segments_summary(
    snapshot_date: Optional[str] = Query(
        None,
        description='기준 날짜 (YYYY-MM-DD). 미입력 시 최신 기준 사용.',
        example='2024-01-01',
    )
) -> List[SegmentSummaryItem]:
    """
    세그먼트별 고객 수 및 RFM 평균값을 반환합니다.
    DB에 저장된 세그먼트 데이터를 조회합니다.
    """
    try:
        from db.segment_queries import get_segment_summary
        df = get_segment_summary(snapshot_date)
        if df.empty:
            raise HTTPException(
                status_code=404,
                detail='저장된 세그먼트 데이터가 없습니다. '
                       'service/segmentation_service.py 를 먼저 실행하세요.',
            )
        return df.to_dict(orient='records')
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f'세그먼트 요약 조회 실패: {str(e)}',
        )


# ── 4. 세그먼트별 고객 목록 ──────────────────────────────────

@router.get(
    '/segments/{segment_name}/customers',
    response_model=List[CustomerInfo],
    summary='세그먼트별 고객 목록 조회',
    description=(
        '특정 세그먼트에 속한 고객 목록을 구매 금액 기준 내림차순으로 반환합니다.'
        '\n\n**segment_name 예시**: Champions, At Risk, New Customers, '
        'Loyal Customers, Hibernating'
    ),
)
async def get_segment_customers(
    segment_name: str,
    limit: int = Query(
        50,
        ge=1,
        le=500,
        description='반환할 최대 고객 수 (1~500, 기본 50)',
    ),
) -> List[CustomerInfo]:
    """
    지정한 세그먼트의 고객 목록을 반환합니다.
    """
    try:
        from db.segment_queries import get_customers_by_segment
        df = get_customers_by_segment(segment_name, limit)
        if df.empty:
            raise HTTPException(
                status_code=404,
                detail=f'세그먼트 "{segment_name}"의 고객이 없습니다. '
                       f'올바른 세그먼트 이름인지 확인하세요.',
            )
        return df.to_dict(orient='records')
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f'고객 목록 조회 실패: {str(e)}',
        )
