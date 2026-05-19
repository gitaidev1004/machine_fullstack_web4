"""
train_student.py
학생 합격 예측 모델 학습 스크립트

실행:
  python data/generate_sample.py   # 먼저 샘플 데이터 생성
  python train_student.py          # 모델 학습 및 저장
"""
import os
import numpy as np
import pandas as pd
import joblib
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.metrics import classification_report, accuracy_score, f1_score

print("=" * 55)
print("  학생 합격 예측 모델 학습")
print("=" * 55)

# ── 데이터 로드
DATA_PATH = "data/raw/student_data.csv"
if not os.path.exists(DATA_PATH):
    print(f"  샘플 데이터가 없습니다. 생성합니다...")
    os.system("python data/generate_sample.py")

df = pd.read_csv(DATA_PATH)
print(f"\n  데이터 크기: {df.shape}")
print(f"  합격 비율: {df['passed'].mean():.2%}")
print(f"\n  처음 5행:\n{df.head().to_string(index=False)}")

# ── 특성·레이블 분리
X = df[["score", "attendance", "extra_activity"]].values
y = df["passed"].values

# ── 데이터 분할
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
print(f"\n  Train: {X_train.shape}  Test: {X_test.shape}")

# ── 파이프라인 구성 (스케일링 + 로지스틱 회귀)
pipe = Pipeline([
    ("scaler", StandardScaler()),
    ("clf",    LogisticRegression(C=1.0, max_iter=500, random_state=42)),
])

# ── 교차 검증
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
cv_scores = cross_val_score(pipe, X_train, y_train, cv=cv, scoring="f1")
print(f"\n  5-Fold CV F1: {cv_scores.round(4)}")
print(f"  평균 CV F1:   {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")

# ── 최종 학습
pipe.fit(X_train, y_train)

# ── 평가
y_pred = pipe.predict(X_test)
y_prob = pipe.predict_proba(X_test)[:, 1]
acc    = accuracy_score(y_test, y_pred)
f1     = f1_score(y_test, y_pred)

print(f"\n  Test Accuracy: {acc:.4f}")
print(f"  Test F1-Score: {f1:.4f}")
print(f"\n  분류 리포트:")
print(classification_report(y_test, y_pred, target_names=["불합격", "합격"]))

# ── 예측 예시
print("  예측 예시:")
examples = [
    [88, 95, 3],   # 합격 가능성 높음
    [55, 75, 1],   # 중간
    [42, 60, 0],   # 불합격 가능성 높음
]
for ex in examples:
    X_ex   = np.array([ex])
    pred   = int(pipe.predict(X_ex)[0])
    prob   = float(pipe.predict_proba(X_ex)[0][1])
    label  = "합격" if pred == 1 else "불합격"
    print(f"    점수={ex[0]}, 출석={ex[1]}%, 활동={ex[2]}개 → {label} (확률: {prob:.4f})")

# ── 모델 저장
os.makedirs("model/saved", exist_ok=True)
MODEL_PATH = "model/saved/student_pipe.joblib"
joblib.dump(pipe, MODEL_PATH, compress=3)
print(f"\n  모델 저장 완료: {MODEL_PATH}")
print(f"  파일 크기: {os.path.getsize(MODEL_PATH) / 1024:.1f} KB")

print("\n✅ 학생 합격 예측 모델 학습 완료!")
print("   uvicorn api.main:app --reload --port 8000 으로 서버를 시작할 수 있습니다.")
