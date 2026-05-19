"""
notebooks/00_hello_ml.py
환경 설정 완료 확인 스크립트
1장 1.3절 (5) 간단 실행 테스트 (Hello ML)

실행: python notebooks/00_hello_ml.py
모든 출력이 정상적으로 나오면 개발 환경 준비 완료!
"""
import sys

print("=" * 55)
print("  AI 머신러닝 풀 스택 웹 서비스 개발 — 환경 확인")
print("=" * 55)

# ── Python 버전 확인
print(f"\n[Python] {sys.version}")

# ── NumPy 테스트
try:
    import numpy as np
    arr = np.array([1, 2, 3, 4, 5])
    print(f"\n[NumPy {np.__version__}]")
    print(f"  배열: {arr}")
    print(f"  합계: {arr.sum()}")
    print(f"  평균: {arr.mean():.2f}")
except ImportError:
    print("\n[NumPy] ✗ 미설치 — pip install numpy")

# ── Pandas 테스트
try:
    import pandas as pd
    df = pd.DataFrame({
        "이름":  ["홍길동", "김영희", "이철수"],
        "점수":  [85, 92, 78],
        "등급":  ["B", "A", "C"],
    })
    print(f"\n[Pandas {pd.__version__}]")
    print(df.to_string(index=False))
    print(f"  평균 점수: {df['점수'].mean():.1f}")
except ImportError:
    print("\n[Pandas] ✗ 미설치 — pip install pandas")

# ── scikit-learn 테스트
try:
    import sklearn
    from sklearn.datasets import load_iris
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import train_test_split
    from sklearn.metrics import accuracy_score

    iris = load_iris()
    X_tr, X_te, y_tr, y_te = train_test_split(
        iris.data, iris.target, test_size=0.2, random_state=42
    )
    clf = LogisticRegression(max_iter=200, random_state=42)
    clf.fit(X_tr, y_tr)
    acc = accuracy_score(y_te, clf.predict(X_te))
    print(f"\n[scikit-learn {sklearn.__version__}]")
    print(f"  Iris 분류 정확도: {acc:.4f}")
except ImportError:
    print("\n[scikit-learn] ✗ 미설치 — pip install scikit-learn")

# ── PyTorch 테스트
try:
    import torch
    x = torch.rand(3, 4)
    print(f"\n[PyTorch {torch.__version__}]")
    print(f"  랜덤 텐서 형태: {x.shape}")
    print(f"  GPU(CUDA) 사용 가능: {torch.cuda.is_available()}")
except ImportError:
    print("\n[PyTorch] ✗ 미설치 — pip install torch")

# ── FastAPI 테스트
try:
    import fastapi
    import uvicorn
    print(f"\n[FastAPI {fastapi.__version__}] uvicorn {uvicorn.__version__}")
    print("  서버 실행: uvicorn api.main:app --reload --port 8000")
except ImportError:
    print("\n[FastAPI] ✗ 미설치 — pip install fastapi uvicorn[standard]")

# ── TensorFlow 테스트 (선택 사항)
try:
    import tensorflow as tf
    print(f"\n[TensorFlow {tf.__version__}]")
    t = tf.constant([[1.0, 2.0], [3.0, 4.0]])
    print(f"  상수 텐서: {t.shape}")
except ImportError:
    print("\n[TensorFlow] 미설치 (선택 사항) — pip install tensorflow")

print("\n" + "=" * 55)
print("  ✅ 환경 확인 완료! 학습을 시작할 준비가 됐습니다.")
print("=" * 55)
