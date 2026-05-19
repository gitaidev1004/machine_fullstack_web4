"""
MLflow autolog 활용 - Ridge 회귀 자동 추적
파일: mlops/experiments/train_v1_autolog.py
"""

import mlflow
import mlflow.sklearn
from sklearn.datasets import fetch_california_housing
from sklearn.linear_model import Ridge
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

mlflow.set_tracking_uri('http://localhost:5000')
mlflow.set_experiment('housing-price-prediction')

# autolog 활성화: fit() 호출 시 파라미터·메트릭·모델 자동 기록
mlflow.sklearn.autolog(
    log_model_signatures=True,
    log_input_examples=True,
)

housing = fetch_california_housing()
X, y = housing.data, housing.target
X_tr, X_te, y_tr, y_te = train_test_split(
    X, y, test_size=0.2, random_state=42
)

with mlflow.start_run(run_name='ridge_autolog'):
    pipe = Pipeline([
        ('scaler', StandardScaler()),
        ('model',  Ridge(alpha=1.0)),
    ])
    pipe.fit(X_tr, y_tr)   # autolog가 파라미터·메트릭·모델 자동 기록
    print('autolog 실험 완료. MLflow UI에서 결과를 확인하세요.')
    print('접속 주소: http://localhost:5000')
