"""
model/save_example.py
1장 1.5절 (4) 모델 저장 — 버전 관리 및 메타데이터 저장 예시

실행: python model/save_example.py
(notebooks/09_model_flow.py 실행 후 생성된 모델 파일이 필요합니다)
"""
import os
import json
import joblib
import numpy as np
from datetime import datetime
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score

print("=" * 55)
print("  모델 저장 및 버전 관리 실습")
print("=" * 55)

MODEL_DIR = "model/saved"
os.makedirs(MODEL_DIR, exist_ok=True)

# ── 샘플 모델 학습
data = load_breast_cancer()
X, y = data.data, data.target
feat_names = data.feature_names.tolist()

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

pipe = Pipeline([
    ("scaler", StandardScaler()),
    ("clf",    LogisticRegression(C=1.0, max_iter=1000, random_state=42)),
])
pipe.fit(X_train, y_train)

y_pred = pipe.predict(X_test)
y_prob = pipe.predict_proba(X_test)[:, 1]
acc = accuracy_score(y_test, y_pred)
f1  = f1_score(y_test, y_pred)
auc = roc_auc_score(y_test, y_prob)

# ──────────────────────────────────────────────
#  1. 기본 저장 (joblib)
# ──────────────────────────────────────────────
print("\n[1] 기본 저장 — joblib.dump()")

# compress=3: LZ4 압축 (속도·용량 균형)
joblib.dump(pipe, f"{MODEL_DIR}/model.joblib", compress=3)
print(f"  저장: {MODEL_DIR}/model.joblib")

# 로드 및 확인
loaded = joblib.load(f"{MODEL_DIR}/model.joblib")
loaded_pred = loaded.predict(X_test[:5])
print(f"  로드 후 예측 (첫 5개): {loaded_pred}")

# ──────────────────────────────────────────────
#  2. 버전 관리 — 날짜 + 성능 지표 포함 파일명
# ──────────────────────────────────────────────
print("\n[2] 버전 관리 — 날짜·성능 포함 파일명")

timestamp  = datetime.now().strftime("%Y%m%d_%H%M")
model_name = f"logistic_f1{f1:.3f}_{timestamp}.joblib"
model_path = f"{MODEL_DIR}/{model_name}"

joblib.dump(pipe, model_path, compress=3)
print(f"  저장: {model_path}")

# ──────────────────────────────────────────────
#  3. 메타데이터 JSON 저장
# ──────────────────────────────────────────────
print("\n[3] 메타데이터 저장 — JSON")

meta = {
    "model_file":     model_name,
    "model_type":     type(pipe.named_steps["clf"]).__name__,
    "hyperparams":    {"C": 1.0, "max_iter": 1000},
    "trained_at":     timestamp,
    "dataset":        "breast_cancer",
    "n_train":        len(X_train),
    "n_test":         len(X_test),
    "n_features":     len(feat_names),
    "feature_names":  feat_names,
    "metrics": {
        "accuracy":  round(float(acc), 4),
        "f1_score":  round(float(f1),  4),
        "auc_roc":   round(float(auc), 4),
    },
    "classes":        data.target_names.tolist(),
}

meta_path = f"{MODEL_DIR}/model_meta_{timestamp}.json"
with open(meta_path, "w", encoding="utf-8") as f:
    json.dump(meta, f, ensure_ascii=False, indent=2)

print(f"  저장: {meta_path}")
print(f"  주요 지표: Acc={acc:.4f}, F1={f1:.4f}, AUC={auc:.4f}")

# ──────────────────────────────────────────────
#  4. 저장된 모델 목록 조회
# ──────────────────────────────────────────────
print("\n[4] 저장된 모델 목록")

joblib_files = [f for f in os.listdir(MODEL_DIR) if f.endswith(".joblib")]
json_files   = [f for f in os.listdir(MODEL_DIR) if f.endswith(".json")]

print(f"  모델 파일 ({len(joblib_files)}개):")
for f in sorted(joblib_files):
    size = os.path.getsize(f"{MODEL_DIR}/{f}") / 1024
    print(f"    {f}  ({size:.1f} KB)")

print(f"\n  메타데이터 파일 ({len(json_files)}개):")
for f in sorted(json_files):
    print(f"    {f}")

# ──────────────────────────────────────────────
#  5. 가장 최신 모델 로드
# ──────────────────────────────────────────────
print("\n[5] 가장 최신 모델 로드")

latest = sorted(joblib_files)[-1] if joblib_files else None
if latest:
    best_model = joblib.load(f"{MODEL_DIR}/{latest}")
    test_acc   = best_model.score(X_test, y_test)
    print(f"  로드: {latest}")
    print(f"  Test Accuracy: {test_acc:.4f}")

    # 새 데이터 예측
    new_X  = np.random.randn(3, X.shape[1])
    preds  = best_model.predict(new_X)
    probs  = best_model.predict_proba(new_X)[:, 1]
    labels = data.target_names
    print(f"\n  새 데이터 예측 (3건):")
    for i, (p, prob) in enumerate(zip(preds, probs)):
        print(f"    샘플 {i+1}: {labels[p]} (확률: {prob:.4f})")

# ──────────────────────────────────────────────
#  6. 저장 방법 비교
# ──────────────────────────────────────────────
print("\n[6] 저장 방법 비교")

comparison = [
    ["joblib",  "NumPy 배열 압축·빠른 속도", "Python 전용",       "scikit-learn 모델 (권장)"],
    ["pickle",  "Python 표준·범용",           "느림·보안 위험",    "소규모 단순 객체"],
    ["ONNX",    "다언어·프레임워크 호환",      "변환 과정 필요",    "프로덕션 교차 플랫폼 배포"],
    ["MLflow",  "실험 추적·레지스트리 관리",   "별도 서버 필요",    "5장 MLOps (체계적 관리)"],
]
header = ["방법", "장점", "단점", "권장 상황"]
col_w  = [10, 22, 18, 28]
print("  " + "  ".join(h.ljust(w) for h, w in zip(header, col_w)))
print("  " + "-" * 84)
for row in comparison:
    print("  " + "  ".join(v.ljust(w) for v, w in zip(row, col_w)))

print("\n✅ 모델 저장 및 버전 관리 실습 완료!")
