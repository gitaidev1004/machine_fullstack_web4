"""
모델 자동 재학습 파이프라인 - GradientBoosting + 특성 엔지니어링
파일: mlops/pipelines/retrain.py
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(__file__))))

import mlflow
import mlflow.sklearn
import numpy as np
from sklearn.datasets import fetch_california_housing
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_squared_error, r2_score
from datetime import datetime

from mlops.experiments.feature_engineering import engineer_features

mlflow.set_tracking_uri('http://localhost:5000')
mlflow.set_experiment('housing-price-prediction')


def retrain_model(tag: str = 'retrain') -> tuple:
    """전체 재학습 파이프라인 실행"""
    run_name = f'{tag}_{datetime.now().strftime("%Y%m%d_%H%M")}'

    with mlflow.start_run(run_name=run_name):
        # 1. 데이터 준비
        housing = fetch_california_housing(as_frame=True)
        df = housing.frame
        df = engineer_features(df)  # 특성 엔지니어링 적용

        feature_cols = [c for c in df.columns if c != 'MedHouseVal']
        X = df[feature_cols].values
        y = df['MedHouseVal'].values

        X_tr, X_te, y_tr, y_te = train_test_split(
            X, y, test_size=0.2, random_state=42
        )

        # 2. 파라미터 기록
        mlflow.log_param('feature_count', len(feature_cols))
        mlflow.log_param('features',      str(feature_cols))
        mlflow.log_param('train_size',    len(X_tr))
        mlflow.log_param('test_size',     len(X_te))

        # 3. 하이퍼파라미터 그리드 탐색
        pipe = Pipeline([
            ('scaler', StandardScaler()),
            ('model',  GradientBoostingRegressor(random_state=42)),
        ])
        param_grid = {
            'model__n_estimators':  [100, 200],
            'model__max_depth':     [3, 5],
            'model__learning_rate': [0.05, 0.1],
        }
        grid = GridSearchCV(
            pipe, param_grid,
            cv=5,
            scoring='neg_root_mean_squared_error',
            n_jobs=-1,
            verbose=1,
        )
        grid.fit(X_tr, y_tr)

        # 4. 결과 기록
        best_params = grid.best_params_
        mlflow.log_params(best_params)

        y_pred = grid.best_estimator_.predict(X_te)
        rmse = float(np.sqrt(mean_squared_error(y_te, y_pred)))
        r2   = float(r2_score(y_te, y_pred))
        mlflow.log_metric('rmse',    rmse)
        mlflow.log_metric('r2',      r2)
        mlflow.log_metric('cv_rmse', float(-grid.best_score_))

        # 5. 최적 모델 레지스트리 등록
        mlflow.sklearn.log_model(
            grid.best_estimator_, 'model',
            registered_model_name='HousingPricePredictor',
        )

        print(f'재학습 완료 | RMSE: {rmse:.4f} | R²: {r2:.4f}')
        print(f'최적 파라미터: {best_params}')
        return rmse, r2


if __name__ == '__main__':
    retrain_model(tag='gbr_engineered')
