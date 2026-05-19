"""
자동 재학습 및 성능 모니터링 스케줄러
파일: mlops/pipelines/scheduler.py

의존성 설치: pip install apscheduler
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(__file__))))

import time
import logging
from apscheduler.schedulers.background import BackgroundScheduler
from apscheduler.triggers.cron import CronTrigger

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s [%(levelname)s] %(name)s: %(message)s',
)
logger = logging.getLogger('mlops.scheduler')

scheduler = BackgroundScheduler(timezone='Asia/Seoul')


def scheduled_retrain():
    """주간 정기 재학습 작업"""
    logger.info('정기 재학습 시작...')
    try:
        from mlops.pipelines.retrain import retrain_model
        from mlops.pipelines.sync_to_db import sync_runs_to_db

        rmse, r2 = retrain_model(tag='weekly_retrain')
        sync_runs_to_db('housing-price-prediction', last_n=5)
        logger.info(f'재학습 완료: RMSE={rmse:.4f}, R²={r2:.4f}')
    except Exception as e:
        logger.error(f'재학습 실패: {e}', exc_info=True)


def scheduled_drift_check():
    """일일 성능 드리프트 모니터링 작업"""
    logger.info('성능 드리프트 검사 시작...')
    try:
        from service.model_loader import registry
        from mlops.pipelines.drift_detection import check_performance_drift
        from sklearn.datasets import fetch_california_housing
        from sklearn.model_selection import train_test_split

        model = registry.load_model('Production')

        # 실제 운영 환경에서는 최근 수집된 실데이터로 교체
        housing = fetch_california_housing()
        _, X_te, _, y_te = train_test_split(
            housing.data, housing.target,
            test_size=0.1, random_state=99,
        )

        needs_retrain = check_performance_drift(
            model, X_te, y_te, rmse_threshold=0.6
        )
        if needs_retrain:
            logger.warning('드리프트 감지! 즉시 재학습 실행')
            scheduled_retrain()

    except Exception as e:
        logger.error(f'드리프트 검사 실패: {e}', exc_info=True)


def scheduled_sync():
    """6시간마다 MLflow → DB 동기화"""
    logger.info('MLflow → DB 동기화 시작...')
    try:
        from mlops.pipelines.sync_to_db import sync_runs_to_db
        sync_runs_to_db('housing-price-prediction', last_n=10)
    except Exception as e:
        logger.error(f'동기화 실패: {e}', exc_info=True)


def register_jobs():
    """스케줄 작업 등록"""
    # 매일 오전 2시 성능 모니터링
    scheduler.add_job(
        scheduled_drift_check,
        CronTrigger(hour=2, minute=0),
        id='drift_check',
        name='일일 드리프트 감지',
        replace_existing=True,
    )
    # 매주 월요일 오전 3시 정기 재학습
    scheduler.add_job(
        scheduled_retrain,
        CronTrigger(day_of_week='mon', hour=3, minute=0),
        id='weekly_retrain',
        name='주간 정기 재학습',
        replace_existing=True,
    )
    # 6시간마다 DB 동기화
    scheduler.add_job(
        scheduled_sync,
        CronTrigger(hour='*/6', minute=10),
        id='sync_to_db',
        name='MLflow DB 동기화',
        replace_existing=True,
    )
    logger.info('스케줄 작업 등록 완료:')
    for job in scheduler.get_jobs():
        logger.info(f'  - {job.name} ({job.id})')


if __name__ == '__main__':
    register_jobs()
    scheduler.start()
    logger.info('스케줄러 시작. Ctrl+C로 종료')
    try:
        while True:
            time.sleep(60)
    except (KeyboardInterrupt, SystemExit):
        scheduler.shutdown()
        logger.info('스케줄러 종료')
