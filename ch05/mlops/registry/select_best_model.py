"""
최적 모델 자동 선택 - 메트릭 기반
파일: mlops/registry/select_best_model.py
"""

import mlflow
from mlflow.tracking import MlflowClient
import pandas as pd

mlflow.set_tracking_uri('http://localhost:5000')
client = MlflowClient()

EXPERIMENT_NAME = 'housing-price-prediction'


def find_best_run(metric: str = 'rmse', ascending: bool = True):
    """메트릭 기준으로 최적 run 반환"""
    experiment = client.get_experiment_by_name(EXPERIMENT_NAME)
    if experiment is None:
        raise ValueError(f'실험 {EXPERIMENT_NAME}이 존재하지 않습니다.')

    order = 'ASC' if ascending else 'DESC'
    runs = client.search_runs(
        experiment_ids=[experiment.experiment_id],
        filter_string='status = "FINISHED"',
        order_by=[f'metrics.{metric} {order}'],
        max_results=20,
    )

    # 결과를 데이터프레임으로 정리
    data = []
    for r in runs:
        data.append({
            'run_id':       r.info.run_id[:8],
            'run_name':     r.data.tags.get('mlflow.runName', 'N/A'),
            'rmse':         r.data.metrics.get('rmse', None),
            'r2':           r.data.metrics.get('r2', None),
            'n_estimators': r.data.params.get('n_estimators', 'N/A'),
            'max_depth':    r.data.params.get('max_depth', 'N/A'),
        })

    df = pd.DataFrame(data)
    print('\n=== 실험 결과 비교 ===')
    print(df.to_string(index=False))

    best = runs[0] if runs else None
    return best


def auto_promote_best(rmse_threshold: float = 0.5):
    """RMSE 임계값 이하인 최적 모델을 자동으로 Staging으로 승격"""
    best = find_best_run('rmse', ascending=True)
    if best is None:
        print('완료된 실험이 없습니다.')
        return

    best_rmse = best.data.metrics.get('rmse', float('inf'))
    print(f'\n최적 Run ID: {best.info.run_id}')
    print(f'최적 RMSE : {best_rmse:.4f}')

    if best_rmse <= rmse_threshold:
        # 레지스트리에서 해당 run_id의 모델 버전 찾기
        from mlflow.tracking import MlflowClient
        c = MlflowClient()
        versions = c.search_model_versions(
            f"name='HousingPricePredictor' and run_id='{best.info.run_id}'"
        )
        if versions:
            version = versions[0].version
            c.transition_model_version_stage(
                name='HousingPricePredictor',
                version=version,
                stage='Staging',
                archive_existing_versions=False,
            )
            print(f'✅ v{version} → Staging 자동 승격 완료 (RMSE: {best_rmse:.4f})')
        else:
            print('레지스트리에 등록된 버전을 찾을 수 없습니다.')
    else:
        print(f'⚠️  RMSE {best_rmse:.4f} > 임계값 {rmse_threshold}: 승격 보류')


if __name__ == '__main__':
    auto_promote_best(rmse_threshold=0.5)
