"""
MLflow 모델 레지스트리 관리 - 버전 승격 및 롤백
파일: mlops/registry/promote_model.py
"""

import mlflow
from mlflow.tracking import MlflowClient

mlflow.set_tracking_uri('http://localhost:5000')
client = MlflowClient()

MODEL_NAME = 'HousingPricePredictor'


def list_model_versions():
    """등록된 모든 버전 정보 출력"""
    versions = client.search_model_versions(f"name='{MODEL_NAME}'")
    print(f'\n=== {MODEL_NAME} 버전 목록 ===')
    for v in versions:
        print(
            f'  버전: {v.version:3s} | '
            f'상태: {v.current_stage:12s} | '
            f'Run ID: {v.run_id[:8]}...'
        )
    return versions


def promote_to_staging(version: str):
    """지정 버전을 Staging으로 전환"""
    client.transition_model_version_stage(
        name=MODEL_NAME,
        version=str(version),
        stage='Staging',
        archive_existing_versions=False,
    )
    print(f'v{version} → Staging 전환 완료')


def promote_to_production(version: str):
    """지정 버전을 Production으로 전환, 기존 Production 자동 보관"""
    client.transition_model_version_stage(
        name=MODEL_NAME,
        version=str(version),
        stage='Production',
        archive_existing_versions=True,  # 기존 Production → Archived
    )
    print(f'v{version} → Production 전환 완료')


def archive_version(version: str):
    """지정 버전을 Archived 상태로 전환 (비활성화)"""
    client.transition_model_version_stage(
        name=MODEL_NAME,
        version=str(version),
        stage='Archived',
    )
    print(f'v{version} → Archived 전환 완료')


def load_production_model():
    """현재 Production 상태 모델 로드"""
    model_uri = f'models:/{MODEL_NAME}/Production'
    model = mlflow.sklearn.load_model(model_uri)
    print(f'Production 모델 로드 완료: {type(model).__name__}')
    return model


def add_model_description(version: str, description: str):
    """모델 버전에 설명 추가"""
    client.update_model_version(
        name=MODEL_NAME,
        version=str(version),
        description=description,
    )
    print(f'v{version} 설명 업데이트 완료')


if __name__ == '__main__':
    versions = list_model_versions()
    if versions:
        latest = versions[-1].version
        print(f'\n최신 버전 {latest}을 Staging → Production으로 승격합니다.')
        promote_to_staging(latest)
        promote_to_production(latest)
        prod_model = load_production_model()
        add_model_description(
            latest,
            'GradientBoosting with feature engineering. RMSE < 0.5 달성.',
        )
    else:
        print('등록된 모델이 없습니다. 먼저 train_v1.py를 실행하세요.')
