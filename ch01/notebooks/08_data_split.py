"""
notebooks/08_data_split.py
1장 1.4절 (4) 데이터 분할 — Train/Validation/Test 실습

실행: python notebooks/08_data_split.py
"""
import numpy as np
from sklearn.model_selection import (
    train_test_split,
    StratifiedKFold,
    cross_val_score,
    KFold,
)
from sklearn.datasets import make_classification
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

print("=" * 55)
print("  데이터 분할 실습 — Train/Validation/Test")
print("=" * 55)

# ──────────────────────────────────────────────
#  샘플 데이터 생성
# ──────────────────────────────────────────────
X, y = make_classification(
    n_samples=1000,
    n_features=15,
    n_informative=8,
    n_classes=2,
    class_sep=0.8,
    random_state=42,
)
print(f"\n  생성된 데이터: X={X.shape}, y={y.shape}")
print(f"  클래스 분포: 0={np.sum(y==0)}, 1={np.sum(y==1)}")

# ──────────────────────────────────────────────
#  1. 2분할 (Train / Test)
# ──────────────────────────────────────────────
print("\n[1] 2분할 — Train(80%) / Test(20%)")

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y,          # 클래스 비율 유지
)
print(f"  Train:  {X_train.shape}  클래스 1 비율: {y_train.mean():.3f}")
print(f"  Test:   {X_test.shape}   클래스 1 비율: {y_test.mean():.3f}")

# ──────────────────────────────────────────────
#  2. 3분할 (Train / Validation / Test)
# ──────────────────────────────────────────────
print("\n[2] 3분할 — Train(60%) / Val(20%) / Test(20%)")

# Step 1: Train+Val 80% / Test 20%
X_trainval, X_test2, y_trainval, y_test2 = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
# Step 2: Train 75% of 80% = 60% / Val 25% of 80% = 20%
X_train2, X_val2, y_train2, y_val2 = train_test_split(
    X_trainval, y_trainval,
    test_size=0.25, random_state=42, stratify=y_trainval
)

print(f"  Train:      {X_train2.shape}  ({len(y_train2)}건, {len(y_train2)/len(y)*100:.0f}%)")
print(f"  Validation: {X_val2.shape}   ({len(y_val2)}건, {len(y_val2)/len(y)*100:.0f}%)")
print(f"  Test:       {X_test2.shape}   ({len(y_test2)}건, {len(y_test2)/len(y)*100:.0f}%)")

# 클래스 비율 확인
print(f"\n  클래스 1 비율 — Train:{y_train2.mean():.3f}, Val:{y_val2.mean():.3f}, Test:{y_test2.mean():.3f}")

# ──────────────────────────────────────────────
#  3. K-Fold 교차 검증
# ──────────────────────────────────────────────
print("\n[3] K-Fold 교차 검증 (K=5)")

# StratifiedKFold: 각 폴드의 클래스 비율 유지
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

fold_results = []
for fold, (tr_idx, val_idx) in enumerate(skf.split(X_trainval, y_trainval), 1):
    X_tr_f  = X_trainval[tr_idx]
    X_val_f = X_trainval[val_idx]
    y_tr_f  = y_trainval[tr_idx]
    y_val_f = y_trainval[val_idx]

    # 간단한 모델 학습
    pipe = Pipeline([("sc", StandardScaler()), ("clf", LogisticRegression(max_iter=500))])
    pipe.fit(X_tr_f, y_tr_f)
    acc = pipe.score(X_val_f, y_val_f)
    fold_results.append(acc)
    print(f"  Fold {fold}: Train={len(tr_idx)}건, Val={len(val_idx)}건 | Val Acc={acc:.4f}")

print(f"\n  평균 CV Accuracy: {np.mean(fold_results):.4f} ± {np.std(fold_results):.4f}")

# ──────────────────────────────────────────────
#  4. cross_val_score 단축 사용
# ──────────────────────────────────────────────
print("\n[4] cross_val_score 단축 API")

pipe_cv = Pipeline([("sc", StandardScaler()), ("clf", LogisticRegression(max_iter=500))])
cv_scores = cross_val_score(
    pipe_cv, X_trainval, y_trainval,
    cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=42),
    scoring="accuracy",
    n_jobs=-1,
)
print(f"  5-Fold CV 점수: {cv_scores.round(4)}")
print(f"  평균: {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")

# ──────────────────────────────────────────────
#  5. 최종 테스트 평가 (Train+Val로 재학습)
# ──────────────────────────────────────────────
print("\n[5] 최종 평가 — 전체 Train+Val로 재학습 후 Test 평가")

# 모든 튜닝이 끝난 후 Train+Val 전체로 최종 학습
final_pipe = Pipeline([("sc", StandardScaler()), ("clf", LogisticRegression(max_iter=500))])
final_pipe.fit(X_trainval, y_trainval)
test_acc = final_pipe.score(X_test2, y_test2)

print(f"  CV 평균 Accuracy (Train+Val): {cv_scores.mean():.4f}")
print(f"  최종 Test Accuracy:           {test_acc:.4f}")
print(f"\n  ⚠ Test 데이터는 최종 평가에만 1번 사용!")
print(f"     학습·튜닝 과정에서는 절대 Test를 보지 마세요.")

print("\n✅ 데이터 분할 실습 완료!")
