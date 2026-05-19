"""
MLflow 실험 추적 - RandomForest 기본 실험
파일: mlops/experiments/train_v1.py
"""

import mlflow
import mlflow.sklearn
from sklearn.datasets import fetch_california_housing
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
import numpy as np

# MLflow 추적 서버 URI 설정
mlflow.set_tracking_uri('http://localhost:5000')

# 실험 이름 설정 (없으면 자동 생성)
mlflow.set_experiment('housing-price-prediction')

# 하이퍼파라미터
PARAMS = {
    'n_estimators':    100,
    'max_depth':       10,
    'min_samples_split': 5,
    'random_state':    42,
}


def run_experiment():
    with mlflow.start_run(run_name='random_forest_v1') as run:
        # 1. 데이터 로드
        housing = fetch_california_housing()
        X, y = housing.data, housing.target
        X_tr, X_te, y_tr, y_te = train_test_split(
            X, y, test_size=0.2, random_state=42
        )

        # 2. 파라미터 기록
        mlflow.log_params(PARAMS)
        mlflow.log_param('data_shape', str(X.shape))
        mlflow.log_param('feature_names', str(list(housing.feature_names)))

        # 3. 모델 파이프라인 학습
        pipe = Pipeline([
            ('scaler', StandardScaler()),
            ('model',  RandomForestRegressor(**PARAMS)),
        ])
        pipe.fit(X_tr, y_tr)

        # 4. 성능 평가
        y_pred = pipe.predict(X_te)
        rmse = float(np.sqrt(mean_squared_error(y_te, y_pred)))
        r2   = float(r2_score(y_te, y_pred))

        # 5. 메트릭 기록
        mlflow.log_metric('rmse',      rmse)
        mlflow.log_metric('r2',        r2)
        mlflow.log_metric('test_size', len(X_te))

        # 6. 모델 저장 (MLflow 아티팩트 + 레지스트리 등록)
        mlflow.sklearn.log_model(
            pipe, 'model',
            registered_model_name='HousingPricePredictor',
        )

        print(f'Run ID : {run.info.run_id}')
        print(f'RMSE   : {rmse:.4f}')
        print(f'R²     : {r2:.4f}')
        return run.info.run_id, rmse, r2


if __name__ == '__main__':
    run_experiment()
