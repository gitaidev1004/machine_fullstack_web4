"""
service/ml_segmentation_service.py
K-Means 모델 기반 고객 세그먼트 예측 서비스
서버 시작 시 모델을 메모리에 로드하고
RFM 입력값으로 세그먼트와 마케팅 전략을 반환합니다.
"""

import numpy as np
import joblib
import json
import os
from sklearn.metrics.pairwise import euclidean_distances

# ── 모델 경로
MODEL_PATH     = 'model/saved/kmeans_model.joblib'
SCALER_PATH    = 'model/saved/kmeans_scaler.joblib'
LABEL_MAP_PATH = 'model/saved/label_map.json'

# ── 모델 로드 (모듈 임포트 시 1회만 실행)
def _load_models():
    """모델 파일 로드. 파일이 없으면 안내 메시지 출력."""
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(
            f'모델 파일이 없습니다: {MODEL_PATH}\n'
            f'먼저 python model/clustering/kmeans_model.py 를 실행하세요.'
        )
    km     = joblib.load(MODEL_PATH)
    scaler = joblib.load(SCALER_PATH)

    label_map = {}
    if os.path.exists(LABEL_MAP_PATH):
        with open(LABEL_MAP_PATH, 'r', encoding='utf-8') as f:
            raw = json.load(f)
            label_map = {int(k): v for k, v in raw.items()}
    else:
        # 기본 레이블
        label_map = {i: f'Cluster_{i}' for i in range(km.n_clusters)}

    return km, scaler, label_map

try:
    KM_MODEL, KM_SCALER, LABEL_MAP = _load_models()
    print(f'[ml_segmentation_service] 모델 로드 완료 '
          f'(K={KM_MODEL.n_clusters}, 세그먼트: {list(LABEL_MAP.values())})')
except FileNotFoundError as e:
    KM_MODEL = KM_SCALER = LABEL_MAP = None
    print(f'[경고] {e}')


# ── 세그먼트별 마케팅 전략
STRATEGY_MAP = {
    'Champions': (
        'VIP 전용 조기 접근 및 신제품 리뷰어 초청 프로그램을 제공하세요. '
        '연간 감사 이벤트 및 1:1 프리미엄 서비스로 충성도를 유지하세요.'
    ),
    'Loyal Customers': (
        '포인트 적립 프로그램과 회원 등급 승급 혜택을 강조하세요. '
        '구매 리뷰 작성 유도 및 지인 추천 리워드를 제공하세요.'
    ),
    'At Risk': (
        '긴급 재활성화 캠페인을 즉시 실행하세요. '
        '"당신을 그리워합니다" 개인화 메시지와 특별 할인 쿠폰을 발송하세요.'
    ),
    'New Customers': (
        '온보딩 이메일 시리즈로 브랜드와의 관계를 시작하세요. '
        '첫 재구매 유도를 위한 웰컴 쿠폰과 인기 상품 가이드를 제공하세요.'
    ),
    'Hibernating': (
        '대규모 할인 이벤트나 시즌 세일 알림으로 재방문을 유도하세요. '
        '비용 효율적인 이메일 마케팅 위주로 접근하세요.'
    ),
    'Big Spenders': (
        '고가 프리미엄 라인업과 한정판 제품을 우선 안내하세요. '
        '구매 빈도 향상을 위한 정기 구독 서비스를 제안하세요.'
    ),
    'Promising': (
        '업셀링 및 크로스셀링 캠페인을 진행하세요. '
        '관련 상품 추천과 번들 할인으로 평균 주문 금액을 높이세요.'
    ),
}

DEFAULT_STRATEGY = '개인화된 소통과 지속적인 가치 제공으로 고객과의 관계를 강화하세요.'


def predict_segment(
    recency: int,
    frequency: int,
    monetary: float
) -> dict:
    """
    RFM 입력값으로 고객 세그먼트 예측

    Args:
        recency:   마지막 구매 후 경과 일수 (낮을수록 최근)
        frequency: 기간 내 총 구매 횟수
        monetary:  기간 내 총 구매 금액

    Returns:
        dict: cluster_id, segment_name, confidence,
              recommendation, rfm_summary
    """
    if KM_MODEL is None:
        raise RuntimeError(
            '모델이 로드되지 않았습니다. '
            'model/clustering/kmeans_model.py 를 먼저 실행하세요.'
        )

    X        = np.array([[recency, frequency, monetary]])
    X_scaled = KM_SCALER.transform(X)

    # 군집 예측
    cluster_id = int(KM_MODEL.predict(X_scaled)[0])

    # 중심점까지 거리 기반 신뢰도 계산
    distances  = euclidean_distances(X_scaled, KM_MODEL.cluster_centers_)[0]
    inv_dist   = 1.0 / (distances + 1e-9)
    confidence = float(inv_dist[cluster_id] / inv_dist.sum())

    # 세그먼트 이름 및 전략
    segment_name = LABEL_MAP.get(cluster_id, f'Cluster_{cluster_id}')
    recommendation = STRATEGY_MAP.get(segment_name, DEFAULT_STRATEGY)

    return {
        'cluster_id':    cluster_id,
        'segment_name':  segment_name,
        'confidence':    round(confidence, 4),
        'recommendation': recommendation,
        'rfm_summary': {
            'recency':   recency,
            'frequency': frequency,
            'monetary':  round(monetary, 2),
        },
    }


def predict_batch(rfm_list: list[dict]) -> list[dict]:
    """
    여러 고객의 RFM을 배치로 예측

    Args:
        rfm_list: [{'recency': int, 'frequency': int, 'monetary': float}, ...]

    Returns:
        list[dict]: 각 고객의 예측 결과
    """
    if KM_MODEL is None:
        raise RuntimeError('모델이 로드되지 않았습니다.')

    X = np.array([[r['recency'], r['frequency'], r['monetary']]
                  for r in rfm_list])
    X_scaled   = KM_SCALER.transform(X)
    cluster_ids = KM_MODEL.predict(X_scaled)
    distances   = euclidean_distances(X_scaled, KM_MODEL.cluster_centers_)

    results = []
    for i, (cid, rfm) in enumerate(zip(cluster_ids, rfm_list)):
        cid         = int(cid)
        inv_dist    = 1.0 / (distances[i] + 1e-9)
        confidence  = float(inv_dist[cid] / inv_dist.sum())
        seg_name    = LABEL_MAP.get(cid, f'Cluster_{cid}')
        results.append({
            'cluster_id':    cid,
            'segment_name':  seg_name,
            'confidence':    round(confidence, 4),
            'recommendation': STRATEGY_MAP.get(seg_name, DEFAULT_STRATEGY),
            'rfm_summary':   rfm,
        })
    return results


# ── 직접 실행 시 테스트
if __name__ == '__main__':
    test_cases = [
        {'recency': 5,   'frequency': 45, 'monetary': 12500.0,
         'desc': 'Champions 예상 고객'},
        {'recency': 340, 'frequency': 2,  'monetary': 180.0,
         'desc': 'Hibernating 예상 고객'},
        {'recency': 10,  'frequency': 1,  'monetary': 50.0,
         'desc': 'New Customers 예상 고객'},
        {'recency': 200, 'frequency': 20, 'monetary': 9800.0,
         'desc': 'At Risk 예상 고객'},
    ]

    print('=== 세그먼트 예측 테스트 ===\n')
    for tc in test_cases:
        desc = tc.pop('desc')
        try:
            result = predict_segment(**tc)
            print(f'[{desc}]')
            print(f'  입력  : R={tc["recency"]}, F={tc["frequency"]}, '
                  f'M=£{tc["monetary"]:,.0f}')
            print(f'  세그먼트: {result["segment_name"]} '
                  f'(신뢰도: {result["confidence"]:.1%})')
            print(f'  전략  : {result["recommendation"][:60]}...')
            print()
        except Exception as e:
            print(f'[{desc}] 오류: {e}\n')
