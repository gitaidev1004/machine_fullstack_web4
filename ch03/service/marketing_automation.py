"""
service/marketing_automation.py
마케팅 자동화 파이프라인
매일 RFM 재계산 → 군집 갱신 → 이탈 위험 고객 알림
스케줄러(APScheduler 또는 cron)와 연동하여 자동 실행합니다.
"""

import pandas as pd
import numpy as np
import joblib
import json
import os
from datetime import date, timedelta
from db.connection import get_db_connection
from service.segmentation_service import save_segments_to_db


MODEL_PATH     = 'model/saved/kmeans_model.joblib'
SCALER_PATH    = 'model/saved/kmeans_scaler.joblib'
LABEL_MAP_PATH = 'model/saved/label_map.json'


def run_daily_segmentation(target_date: date = None) -> dict:
    """
    매일 실행되는 고객 세분화 파이프라인

    Args:
        target_date: 처리할 기준 날짜. None이면 어제 날짜.

    Returns:
        {'processed': int, 'at_risk': int, 'champions': int}
    """
    if target_date is None:
        target_date = date.today() - timedelta(days=1)

    print(f'\n[{date.today()}] 일별 세분화 파이프라인 시작 (기준일: {target_date})')

    # ── 1. 최신 RFM 데이터 로드
    query = """
        SELECT customer_id, recency, frequency, monetary
        FROM customer_rfm
        WHERE snapshot_date = %s
    """
    try:
        with get_db_connection() as conn:
            df = pd.read_sql_query(query, conn, params=(target_date,))
    except Exception as e:
        print(f'[오류] DB 조회 실패: {e}')
        return {'processed': 0, 'at_risk': 0, 'champions': 0}

    if df.empty:
        print(f'[안내] {target_date} 기준 RFM 데이터 없음 — 파이프라인 종료')
        return {'processed': 0, 'at_risk': 0, 'champions': 0}

    print(f'  RFM 데이터 로드: {len(df):,}명')

    # ── 2. 모델 로드 및 군집 예측
    if not os.path.exists(MODEL_PATH):
        print(f'[오류] 모델 파일 없음: {MODEL_PATH}')
        return {'processed': 0, 'at_risk': 0, 'champions': 0}

    km     = joblib.load(MODEL_PATH)
    scaler = joblib.load(SCALER_PATH)

    with open(LABEL_MAP_PATH, 'r', encoding='utf-8') as f:
        label_map = {int(k): v for k, v in json.load(f).items()}

    feature_cols = ['recency', 'frequency', 'monetary']
    X        = df[feature_cols].values
    X_scaled = scaler.transform(X)
    df['cluster']  = km.predict(X_scaled)
    df['segment']  = df['cluster'].map(label_map)
    df['CustomerID'] = df['customer_id']  # 컬럼명 통일

    print(f'  군집 예측 완료')
    seg_counts = df['segment'].value_counts()
    for seg, cnt in seg_counts.items():
        print(f'    {seg:20s}: {cnt:,}명')

    # ── 3. DB 저장
    saved = save_segments_to_db(df, date.today())
    print(f'  DB 저장 완료: {saved:,}건')

    # ── 4. 이탈 위험 고객 알림
    at_risk_df  = df[df['segment'] == 'At Risk']
    champions_df = df[df['segment'] == 'Champions']

    if len(at_risk_df) > 0:
        print(f'\n[알림] 이탈 위험(At Risk) 고객 {len(at_risk_df):,}명 발견!')
        _notify_at_risk(at_risk_df)

    print(f'\n[완료] 파이프라인 종료')
    print(f'  처리 고객   : {len(df):,}명')
    print(f'  이탈 위험   : {len(at_risk_df):,}명')
    print(f'  VIP(Champion): {len(champions_df):,}명')

    return {
        'processed'  : len(df),
        'at_risk'    : len(at_risk_df),
        'champions'  : len(champions_df),
    }


def _notify_at_risk(at_risk_df: pd.DataFrame) -> None:
    """
    이탈 위험 고객 목록을 마케팅 팀에 전달
    실제 구현 시 SendGrid, Slack Webhook, SMS 등으로 교체하세요.
    """
    top5 = at_risk_df.nlargest(5, 'monetary')[
        ['customer_id', 'recency', 'frequency', 'monetary']
    ]
    print('  [상위 5명 이탈 위험 고객]')
    print(top5.to_string(index=False))

    # TODO: 실제 알림 발송 구현
    # 예시: Slack Webhook
    # import requests
    # webhook_url = os.getenv('SLACK_WEBHOOK_URL')
    # if webhook_url:
    #     msg = f":warning: 이탈 위험 고객 {len(at_risk_df)}명 탐지"
    #     requests.post(webhook_url, json={"text": msg})


def get_segment_changes(
    prev_date: date,
    curr_date: date
) -> pd.DataFrame:
    """
    두 기준 날짜 간 세그먼트 변화 분석

    Args:
        prev_date: 이전 기준 날짜
        curr_date: 현재 기준 날짜

    Returns:
        DataFrame: customer_id, prev_segment, curr_segment, changed
    """
    query = """
        SELECT
            a.customer_id,
            a.segment_name AS prev_segment,
            b.segment_name AS curr_segment,
            (a.segment_name != b.segment_name) AS changed
        FROM customer_segments a
        JOIN customer_segments b
          ON a.customer_id   = b.customer_id
         AND a.model_ver     = b.model_ver
        WHERE a.snapshot_date = %s
          AND b.snapshot_date = %s
        ORDER BY changed DESC, a.customer_id
    """
    with get_db_connection() as conn:
        df = pd.read_sql_query(query, conn, params=(prev_date, curr_date))

    changed = df[df['changed']].shape[0]
    total   = len(df)
    print(f'세그먼트 변화: {changed}/{total}명 ({changed/total:.1%})')

    return df


# ── APScheduler 설정 예시
def start_scheduler():
    """
    APScheduler로 매일 새벽 2시에 파이프라인 자동 실행
    사용법: python -c "from service.marketing_automation import start_scheduler; start_scheduler()"
    """
    try:
        from apscheduler.schedulers.blocking import BlockingScheduler
    except ImportError:
        print('[안내] APScheduler가 설치되지 않았습니다.')
        print('      pip install apscheduler 로 설치 후 사용하세요.')
        return

    scheduler = BlockingScheduler(timezone='Asia/Seoul')
    scheduler.add_job(
        run_daily_segmentation,
        trigger='cron',
        hour=2,
        minute=0,
        id='daily_segmentation',
    )
    print('[스케줄러] 매일 오전 2시에 세분화 파이프라인 실행 예약')
    print('[스케줄러] 중지하려면 Ctrl+C 를 누르세요.')
    try:
        scheduler.start()
    except (KeyboardInterrupt, SystemExit):
        print('[스케줄러] 중지')


# ── 직접 실행 시 테스트
if __name__ == '__main__':
    print('=== 마케팅 자동화 파이프라인 수동 실행 ===')
    result = run_daily_segmentation()
    print(f'\n결과: {result}')
