"""
notebooks/09_model_flow.py
1장 1.5절 (1) 모델 학습 전체 흐름 — End-to-End 실습

데이터 로드 → 분할 → 파이프라인 학습 → 평가 → 저장 → API 연동 확인
실행: python notebooks/09_model_flow.py
"""
import os
import json
import numpy as np
import pandas as pd
import joblib
from datetime import datetime

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix,
    roc_auc_score,
)

print("=" * 60)
print("  ML 모델 전체 흐름 — End-to-End 실습")
print("=" * 60)

# ──────────────────────────────────────────────
#  Step 1: 입력 데이터 로드
# ──────────────────────────────────────────────
print("\n[Step 1] 데이터 로드")

data     = load_breast_cancer()
X        = data.data
y        = data.target
feat_names = data.feature_names.tolist()

print(f"  데이터셋: Breast Cancer Wisconsin")
print(f"  크기: X={X.shape}, y={y.shape}")
print(f"  특성 수: {len(feat_names)}")
print(f"  클래스: {data.target_names.tolist()}")
print(f"  클래스 분포: 악성={np.sum(y==0)}, 양성={np.sum(y==1)}")

# ──────────────────────────────────────────────
#  Step 2: 데이터 분할
# ──────────────────────────────────────────────
print("\n[Step 2] 데이터 분할 (Train 80% / Test 20%)")

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y,
)
print(f"  Train: {X_train.shape} | Test: {X_test.shape}")

# ──────────────────────────────────────────────
#  Step 3: 파이프라인 (전처리 + 모델)
# ──────────────────────────────────────────────
print("\n[Step 3] 파이프라인 구성")

pipe = Pipeline([
    ("scaler", StandardScaler()),
    ("clf",    LogisticRegression(max_iter=1000, random_state=42)),
])
print(f"  Pipeline 단계: {[s[0] for s in pipe.steps]}")

# ──────────────────────────────────────────────
#  Step 4: 학습 (fit)
# ──────────────────────────────────────────────
print("\n[Step 4] 모델 학습")
pipe.fit(X_train, y_train)
print("  학습 완료!")

# ──────────────────────────────────────────────
#  Step 5: 예측
# ──────────────────────────────────────────────
print("\n[Step 5] 예측")
y_pred = pipe.predict(X_test)
y_prob = pipe.predict_proba(X_test)[:, 1]  # 양성 클래스 확률

print(f"  예측 완료: {len(y_pred)}건")
print(f"  처음 5개 예측: {y_pred[:5]}")
print(f"  처음 5개 확률: {y_prob[:5].round(4)}")

# ──────────────────────────────────────────────
#  Step 6: 평가
# ──────────────────────────────────────────────
print("\n[Step 6] 성능 평가")

acc  = accuracy_score(y_test, y_pred)
prec = precision_score(y_test, y_pred)
rec  = recall_score(y_test, y_pred)
f1   = f1_score(y_test, y_pred)
auc  = roc_auc_score(y_test, y_prob)
cm   = confusion_matrix(y_test, y_pred)

print(f"  Accuracy:  {acc:.4f}")
print(f"  Precision: {prec:.4f}")
print(f"  Recall:    {rec:.4f}")
print(f"  F1-Score:  {f1:.4f}")
print(f"  AUC-ROC:   {auc:.4f}")

print(f"\n  Confusion Matrix:")
print(f"  ┌─────────────────────┐")
print(f"  │           예측 악성  예측 양성│")
print(f"  │ 실제 악성   {cm[0,0]:4d}      {cm[0,1]:4d}   │")
print(f"  │ 실제 양성   {cm[1,0]:4d}      {cm[1,1]:4d}   │")
print(f"  └─────────────────────┘")

print(f"\n  분류 리포트:")
print(classification_report(y_test, y_pred, target_names=["악성", "양성"]))

# ──────────────────────────────────────────────
#  Step 6-2: GridSearchCV로 하이퍼파라미터 최적화
# ──────────────────────────────────────────────
print("\n[Step 6-2] GridSearchCV — 하이퍼파라미터 탐색")

param_grid = {
    "clf__C":            [0.01, 0.1, 1.0, 10.0],
    "clf__solver":       ["lbfgs", "saga"],
}

grid = GridSearchCV(
    pipe,
    param_grid,
    cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=42),
    scoring="f1",
    n_jobs=-1,
    verbose=0,
)
grid.fit(X_train, y_train)

print(f"  최적 파라미터: {grid.best_params_}")
print(f"  최적 CV F1:   {grid.best_score_:.4f}")

best_pipe = grid.best_estimator_
best_pred = best_pipe.predict(X_test)
best_prob = best_pipe.predict_proba(X_test)[:, 1]
best_f1   = f1_score(y_test, best_pred)
best_auc  = roc_auc_score(y_test, best_prob)
print(f"  최적 모델 Test F1:    {best_f1:.4f}")
print(f"  최적 모델 Test AUC:   {best_auc:.4f}")

# ──────────────────────────────────────────────
#  Step 7: 모델 저장
# ──────────────────────────────────────────────
print("\n[Step 7] 모델 저장")

os.makedirs("model/saved", exist_ok=True)
timestamp  = datetime.now().strftime("%Y%m%d_%H%M")
model_path = f"model/saved/cancer_pipe_f1{best_f1:.3f}_{timestamp}.joblib"

joblib.dump(best_pipe, model_path, compress=3)
print(f"  저장: {model_path}")

# 메타데이터 저장
meta = {
    "model_path":     model_path,
    "trained_at":     timestamp,
    "dataset":        "breast_cancer",
    "best_params":    grid.best_params_,
    "cv_f1":          round(float(grid.best_score_), 4),
    "test_accuracy":  round(float(accuracy_score(y_test, best_pred)), 4),
    "test_f1":        round(float(best_f1), 4),
    "test_auc":       round(float(best_auc), 4),
    "n_features":     len(feat_names),
    "feature_names":  feat_names,
    "classes":        data.target_names.tolist(),
}
meta_path = f"model/saved/cancer_meta_{timestamp}.json"
with open(meta_path, "w", encoding="utf-8") as f:
    json.dump(meta, f, ensure_ascii=False, indent=2)
print(f"  메타데이터: {meta_path}")

# ──────────────────────────────────────────────
#  Step 8: 로드 후 예측 (서비스 시뮬레이션)
# ──────────────────────────────────────────────
print("\n[Step 8] 모델 로드 후 새 데이터 예측 (서비스 시뮬레이션)")

loaded_pipe = joblib.load(model_path)

# 새 데이터 (테스트셋 처음 3건)
new_samples = X_test[:3]
new_pred    = loaded_pipe.predict(new_samples)
new_prob    = loaded_pipe.predict_proba(new_samples)[:, 1]

print(f"  새 데이터 예측 결과:")
for i, (pred, prob) in enumerate(zip(new_pred, new_prob)):
    label = "양성(정상)" if pred == 1 else "악성"
    print(f"    샘플 {i+1}: {label} (확률: {prob:.4f})")

# ──────────────────────────────────────────────
#  Step 9: 특성 중요도 분석 (RandomForest 비교)
# ──────────────────────────────────────────────
print("\n[Step 9] 랜덤 포레스트로 특성 중요도 분석")

rf_pipe = Pipeline([
    ("scaler", StandardScaler()),
    ("clf",    RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)),
])
rf_pipe.fit(X_train, y_train)
rf_pred = rf_pipe.predict(X_test)
rf_f1   = f1_score(y_test, rf_pred)
print(f"  RandomForest Test F1: {rf_f1:.4f}")

# 특성 중요도 출력 (상위 8개)
importances = rf_pipe.named_steps["clf"].feature_importances_
fi_sorted   = sorted(zip(feat_names, importances), key=lambda x: x[1], reverse=True)[:8]
print(f"\n  특성 중요도 (상위 8개):")
for feat, imp in fi_sorted:
    bar = "█" * int(imp * 100)
    print(f"    {feat[:30]:30s}: {imp:.4f} {bar}")

print("\n" + "=" * 60)
print(f"  ✅ 모델 전체 흐름 완료!")
print(f"     - LogisticRegression Test F1: {best_f1:.4f}")
print(f"     - RandomForest      Test F1: {rf_f1:.4f}")
print(f"     - 저장 파일: {model_path}")
print("=" * 60)
