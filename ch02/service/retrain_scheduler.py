"""
모델 재학습 스케줄러
실행: python service/retrain_scheduler.py
또는 cron: 0 2 * * * python /path/to/retrain_scheduler.py
"""
import schedule
import time
import logging
from datetime import datetime
from db.connection import get_db_connection
from model.node2vec_movie import load_graph_from_db, train_and_save_embeddings

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s [%(levelname)s] %(message)s'
)
log = logging.getLogger(__name__)

RETRAIN_THRESHOLD = 1000  # 새 상호작용 1000개 이상 쌓이면 재학습
_last_retrain_count = 0

def check_and_retrain():
    """새 데이터 확인 후 임계값 초과 시 자동 재학습"""
    global _last_retrain_count
    with get_db_connection() as conn:
        cur = conn.cursor()
        cur.execute('SELECT COUNT(*) FROM ml_ratings')
        current_count = cur.fetchone()[0]

    new_data = current_count - _last_retrain_count
    log.info(f'신규 데이터: {new_data}건 (임계값: {RETRAIN_THRESHOLD})')

    if new_data >= RETRAIN_THRESHOLD:
        log.info('재학습 시작...')
        try:
            G = load_graph_from_db()
            train_and_save_embeddings(G)
            _last_retrain_count = current_count
            log.info('재학습 완료!')
        except Exception as e:
            log.error(f'재학습 실패: {e}')


# 매일 새벽 2시에 재학습 체크
schedule.every().day.at('02:00').do(check_and_retrain)

if __name__ == '__main__':
    log.info('재학습 스케줄러 시작')
    check_and_retrain()  # 시작 시 즉시 1회 실행
    while True:
        schedule.run_pending()
        time.sleep(3600)  # 1시간마다 스케줄 확인