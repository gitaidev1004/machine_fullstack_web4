"""
MLflow 실험 결과를 PostgreSQL로 동기화
파일: mlops/pipelines/sync_to_db.py
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(__file__))))

import mlflow
from mlflow.tracking import MlflowClient
import json
from datetime import datetime
from dotenv import load_dotenv

from db.connection import get_db_connection

load_dotenv()
mlflow.set_tracking_uri(os.getenv('MLFLOW_TRACKING_URI', 'http://localhost:5000'))
client = MlflowClient()


def sync_runs_to_db(experiment_name: str, last_n: int = 10):
    """MLflow 최근 N개 run을 PostgreSQL experiment_log 테이블로 동기화"""
    experiment = client.get_experiment_by_name(experiment_name)
    if not experiment:
        print(f'실험 {experiment_name} 없음')
        return 0

    runs = client.search_runs(
        experiment_ids=[experiment.experiment_id],
        filter_string='status = "FINISHED"',
        order_by=['start_time DESC'],
        max_results=last_n,
    )

    with get_db_connection() as conn:
        cur = conn.cursor()
        inserted = 0

        for run in runs:
            # 이미 저장된 run은 건너뜀
            cur.execute(
                'SELECT id FROM experiment_log WHERE run_id = %s',
                (run.info.run_id,),
            )
            if cur.fetchone():
                continue

            # 실행 시간 계산 (밀리초 → 초)
            if run.info.end_time and run.info.start_time:
                duration = (run.info.end_time - run.info.start_time) / 1000.0
            else:
                duration = None

            # 알고리즘 이름 추출
            algorithm = run.data.params.get(
                'model__class',
                run.data.tags.get('mlflow.source.name', 'Unknown'),
            )

            cur.execute(
                '''
                INSERT INTO experiment_log (
                    experiment_name, run_id, run_name, algorithm,
                    params, metrics, train_duration, created_at
                ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
                ''',
                (
                    experiment_name,
                    run.info.run_id,
                    run.data.tags.get('mlflow.runName', ''),
                    algorithm,
                    json.dumps(run.data.params),
                    json.dumps(run.data.metrics),
                    round(duration, 2) if duration else None,
                    datetime.fromtimestamp(run.info.start_time / 1000.0),
                ),
            )
            inserted += 1

        conn.commit()
        print(f'{inserted}개 run 동기화 완료 (총 {len(runs)}개 조회)')
        return inserted


if __name__ == '__main__':
    sync_runs_to_db('housing-price-prediction', last_n=20)
