"""
데이터 드리프트 및 모델 성능 저하 감지
파일: mlops/pipelines/drift_detection.py
"""

import numpy as np
from scipy import stats
import mlflow
from mlflow.tracking import MlflowClient
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

mlflow.set_tracking_uri('http://localhost:5000')
client = MlflowClient()


def detect_feature_drift(
    ref_data: np.ndarray,
    new_data: np.ndarray,
    feature_names: list,
    threshold: float = 0.05,
) -> dict:
    """
    Kolmogorov-Smirnov 검정으로 특성별 분포 드리프트를 감지합니다.

    Parameters
    ----------
    ref_data      : 학습 당시 참조 데이터 (n_samples, n_features)
    new_data      : 현재 수집된 새 데이터 (n_samples, n_features)
    feature_names : 특성 이름 리스트
    threshold     : 유의수준 (p-value < threshold이면 드리프트 판정)

    Returns
    -------
    dict: 특성별 KS 통계량, p-value, 드리프트 여부
    """
    results = {}
    drifted_features = []

    for i, feat in enumerate(feature_names):
        ks_stat, p_value = stats.ks_2samp(
            ref_data[:, i],
            new_data[:, i],
        )
        is_drifted = p_value < threshold
        results[feat] = {
            'ks_statistic': round(float(ks_stat), 4),
            'p_value':      round(float(p_value), 4),
            'is_drifted':   is_drifted,
        }
        if is_drifted:
            drifted_features.append(feat)

    print('\n=== 특성 드리프트 감지 결과 ===')
    for feat, res in results.items():
        flag = '⚠️ ' if res['is_drifted'] else '✅'
        print(
            f'  {flag} {feat:20s}: '
            f'KS={res["ks_statistic"]:.4f}, '
            f'p={res["p_value"]:.4f}'
        )
    print(f'\n드리프트 감지된 특성: {drifted_features if drifted_features else "없음"}')
    return results


def check_performance_drift(
    model,
    X_new: np.ndarray,
    y_new: np.ndarray,
    rmse_threshold: float = 0.5,
) -> bool:
    """
    현재 데이터에서의 모델 성능을 평가하여 재학습 필요 여부를 판단합니다.

    Parameters
    ----------
    model          : 평가할 sklearn 모델 객체
    X_new          : 새로운 입력 데이터
    y_new          : 새로운 정답 레이블
    rmse_threshold : RMSE 임계값 (이 값 초과 시 재학습 필요)

    Returns
    -------
    bool: True이면 재학습 필요
    """
    y_pred = model.predict(X_new)
    current_rmse = float(np.sqrt(mean_squared_error(y_new, y_pred)))
    current_r2   = float(r2_score(y_new, y_pred))
    current_mae  = float(mean_absolute_error(y_new, y_pred))

    print('\n=== 성능 드리프트 감지 결과 ===')
    print(f'  현재 RMSE : {current_rmse:.4f} (임계값: {rmse_threshold})')
    print(f'  현재 R²   : {current_r2:.4f}')
    print(f'  현재 MAE  : {current_mae:.4f}')

    needs_retrain = current_rmse > rmse_threshold
    if needs_retrain:
        print('  ⚠️  성능 저하 감지: 재학습이 필요합니다!')
    else:
        print('  ✅ 성능 정상: 재학습 불필요')

    return needs_retrain


if __name__ == '__main__':
    # 간단한 동작 테스트
    from sklearn.datasets import fetch_california_housing
    from sklearn.model_selection import train_test_split

    housing = fetch_california_housing()
    X_ref, X_new, y_ref, y_new = train_test_split(
        housing.data, housing.target, test_size=0.3, random_state=42
    )

    # 특성 드리프트 감지 테스트
    detect_feature_drift(X_ref, X_new, list(housing.feature_names))

    # 성능 드리프트 감지 테스트 (더미)
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.preprocessing import StandardScaler
    from sklearn.pipeline import Pipeline

    pipe = Pipeline([
        ('scaler', StandardScaler()),
        ('model',  RandomForestRegressor(n_estimators=50, random_state=42)),
    ])
    pipe.fit(X_ref, y_ref)
    check_performance_drift(pipe, X_new, y_new, rmse_threshold=0.5)
