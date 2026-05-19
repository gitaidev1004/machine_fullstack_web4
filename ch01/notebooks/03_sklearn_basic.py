"""
notebooks/03_sklearn_basic.py
1장 1.3절 (2)-③ scikit-learn — ML 알고리즘 기초 실습

실행: python notebooks/03_sklearn_basic.py
"""
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, classification_report,
    mean_squared_error, r2_score
)
from sklearn.datasets import make_classification, make_regression
from sklearn.pipeline import Pipeline
import sklearn

print("=" * 55)
print("  scikit-learn 기초 실습")
print(f"  버전: {sklearn.__version__}")
print("=" * 55)

# ──────────────────────────────────────────────
#  1. 이진 분류 (Binary Classification)
# ──────────────────────────────────────────────
print("\n[1] 이진 분류 — Logistic Regression")

# 합성 데이터 생성 (1000개 샘플, 10개 특성)
X, y = make_classification(
    n_samples=1000,
    n_features=10,
    n_informative=6,
    n_redundant=2,
    random_state=42,
)
print(f"  데이터: X={X.shape}, y={y.shape}")
print(f"  클래스 분포: 0={np.sum(y==0)}, 1={np.sum(y==1)}")

# 데이터 분할
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# 스케일링
scaler = StandardScaler()
X_train_s = scaler.fit_transform(X_train)   # fit + transform
X_test_s  = scaler.transform(X_test)        # transform only!

# 로지스틱 회귀 학습
clf = LogisticRegression(max_iter=1000, random_state=42)
clf.fit(X_train_s, y_train)

# 예측
y_pred       = clf.predict(X_test_s)
y_prob       = clf.predict_proba(X_test_s)[:, 1]
acc          = accuracy_score(y_test, y_pred)

print(f"\n  Accuracy: {acc:.4f}")
print(f"\n  분류 리포트:")
print(classification_report(y_test, y_pred, target_names=["클래스0", "클래스1"]))

# ──────────────────────────────────────────────
#  2. 회귀 (Regression)
# ──────────────────────────────────────────────
print("\n[2] 회귀 — Linear Regression")

Xr, yr = make_regression(
    n_samples=500,
    n_features=5,
    noise=10.0,
    random_state=42,
)
print(f"  데이터: X={Xr.shape}, y={yr.shape}")

Xr_train, Xr_test, yr_train, yr_test = train_test_split(
    Xr, yr, test_size=0.2, random_state=42
)

sc_r = StandardScaler()
Xr_train_s = sc_r.fit_transform(Xr_train)
Xr_test_s  = sc_r.transform(Xr_test)

reg = LinearRegression()
reg.fit(Xr_train_s, yr_train)
yr_pred = reg.predict(Xr_test_s)

rmse = np.sqrt(mean_squared_error(yr_test, yr_pred))
r2   = r2_score(yr_test, yr_pred)

print(f"\n  RMSE: {rmse:.4f}")
print(f"  R²  : {r2:.4f}")
print(f"  계수 (첫 5개): {reg.coef_[:5].round(4)}")
print(f"  절편: {reg.intercept_:.4f}")

# ──────────────────────────────────────────────
#  3. 랜덤 포레스트 분류
# ──────────────────────────────────────────────
print("\n[3] 랜덤 포레스트 분류")

rf = RandomForestClassifier(
    n_estimators=100,
    max_depth=5,
    random_state=42,
    n_jobs=-1,
)
rf.fit(X_train_s, y_train)
y_pred_rf = rf.predict(X_test_s)
acc_rf = accuracy_score(y_test, y_pred_rf)

print(f"  Accuracy: {acc_rf:.4f}")
print(f"\n  특성 중요도 (상위 5개):")
fi = sorted(enumerate(rf.feature_importances_), key=lambda x: x[1], reverse=True)[:5]
for idx, imp in fi:
    bar = "█" * int(imp * 100)
    print(f"    Feature {idx:2d}: {imp:.4f} {bar}")

# ──────────────────────────────────────────────
#  4. Pipeline 사용법
# ──────────────────────────────────────────────
print("\n[4] Pipeline — 전처리 + 모델 통합")

pipe = Pipeline([
    ("scaler", StandardScaler()),
    ("clf",    LogisticRegression(max_iter=1000, random_state=42)),
])

# fit → predict 한 번에
pipe.fit(X_train, y_train)
y_pred_pipe = pipe.predict(X_test)
acc_pipe = accuracy_score(y_test, y_pred_pipe)
print(f"  Pipeline Accuracy: {acc_pipe:.4f}")

# 새 데이터 예측 (전처리 자동 적용)
new_data = np.random.randn(3, 10)
new_pred = pipe.predict(new_data)
new_prob = pipe.predict_proba(new_data)[:, 1]
print(f"\n  새 데이터 예측 (3건):")
for i, (p, prob) in enumerate(zip(new_pred, new_prob)):
    print(f"    샘플 {i+1}: 클래스={p}, 확률={prob:.4f}")

# ──────────────────────────────────────────────
#  5. 모델 저장 및 로드
# ──────────────────────────────────────────────
print("\n[5] 모델 저장 및 로드 (joblib)")
import joblib, os
os.makedirs("model/saved", exist_ok=True)

joblib.dump(pipe, "model/saved/logistic_pipe.joblib", compress=3)
print("  저장: model/saved/logistic_pipe.joblib")

loaded = joblib.load("model/saved/logistic_pipe.joblib")
test_pred = loaded.predict(X_test[:5])
print(f"  로드 후 예측 (첫 5개): {test_pred}")

print("\n✅ scikit-learn 기초 실습 완료!")
