"""
notebooks/07_preprocessing.py
1장 1.4절 (3) 데이터 전처리 — 결측치 처리 및 스케일링 실습

실행: python notebooks/07_preprocessing.py
"""
import pandas as pd
import numpy as np
from sklearn.impute import SimpleImputer, KNNImputer
from sklearn.preprocessing import (
    StandardScaler, MinMaxScaler, RobustScaler,
    LabelEncoder, OneHotEncoder
)

print("=" * 55)
print("  데이터 전처리 실습 — 결측치·스케일링·인코딩")
print("=" * 55)

# ──────────────────────────────────────────────
#  1. 결측치 처리
# ──────────────────────────────────────────────
print("\n[1] 결측치 처리")

# 결측치가 있는 샘플 데이터 생성
rng = np.random.default_rng(seed=42)
n = 20
df = pd.DataFrame({
    "age":      [25, np.nan, 35, 28, np.nan, 42, 31, np.nan, 27, 38,
                 np.nan, 45, 29, 33, np.nan, 36, 24, 41, np.nan, 30],
    "income":   [3000, 4500, np.nan, 3200, 5000, np.nan, 2800, 4200, 3600, np.nan,
                 4100, np.nan, 2900, 3800, 4700, np.nan, 3100, 4900, 3400, np.nan],
    "score":    rng.uniform(0, 100, size=n).tolist(),
    "city":     ["서울", np.nan, "부산", "서울", np.nan, "대구", "서울", "부산",
                 np.nan, "대구", "서울", "인천", np.nan, "부산", "서울",
                 "대구", np.nan, "인천", "서울", np.nan],
    "category": rng.choice(["A", "B", "C", None], size=n, p=[0.4, 0.3, 0.2, 0.1]).tolist(),
})

print(f"\n  데이터 크기: {df.shape}")
print(f"\n  결측치 현황:")
miss = df.isnull().sum()
miss_pct = (df.isnull().mean() * 100).round(1)
miss_df = pd.DataFrame({"결측치 수": miss, "비율(%)": miss_pct})
print(miss_df)

# ── 1-1. 삭제 (결측 비율 < 5% 열 대상)
print(f"\n  ① 행 삭제 (score 결측 기준):")
df_dropna = df.dropna(subset=["score"])
print(f"     {df.shape[0]}행 → {df_dropna.shape[0]}행 (score 결측 없음)")

# ── 1-2. 수치형 — 평균값 대체
print(f"\n  ② 수치형 — 평균값 대체 (SimpleImputer)")
num_cols = ["age", "income", "score"]
num_imp = SimpleImputer(strategy="mean")
df[num_cols] = num_imp.fit_transform(df[num_cols])
print(f"     age 평균: {df['age'].mean():.1f}")
print(f"     income 평균: {df['income'].mean():.1f}")

# ── 1-3. 범주형 — 최빈값 대체
print(f"\n  ③ 범주형 — 최빈값 대체 (SimpleImputer)")
cat_cols = ["city", "category"]
cat_imp = SimpleImputer(strategy="most_frequent")
df[cat_cols] = cat_imp.fit_transform(df[cat_cols])

print(f"     city 최빈값: {df['city'].mode()[0]}")
print(f"     category 최빈값: {df['category'].mode()[0]}")

# 결측치 처리 완료 확인
print(f"\n  처리 후 결측치 수:\n{df.isnull().sum()}")

# ── 1-4. KNN 대체 예시
print(f"\n  ④ KNN 대체 (KNNImputer) — 수치형 데이터")
df_knn = pd.DataFrame({
    "x1": [1, 2, np.nan, 4, 5],
    "x2": [10, 20, 30, np.nan, 50],
    "x3": [100, 200, 300, 400, np.nan],
})
print(f"  원본:\n{df_knn}")
knn_imp = KNNImputer(n_neighbors=2)
df_knn_filled = pd.DataFrame(knn_imp.fit_transform(df_knn), columns=df_knn.columns)
print(f"\n  KNN 대체 후:\n{df_knn_filled.round(2)}")

# ──────────────────────────────────────────────
#  2. 정규화 / 스케일링
# ──────────────────────────────────────────────
print("\n[2] 정규화 / 스케일링")

# 스케일이 다른 샘플 데이터
X = np.array([
    [1000,  0.5,  25],
    [2000,  0.8,  30],
    [500,   0.2,  22],
    [3000,  0.9,  45],
    [1500,  0.6,  38],
    [800,   0.3,  28],
])
print(f"  원본 데이터 (income, ratio, age):\n{X}")

# ── 2-1. StandardScaler
ss = StandardScaler()
X_std = ss.fit_transform(X)
print(f"\n  ① StandardScaler (평균=0, 표준편차=1):")
print(X_std.round(3))
print(f"     평균: {X_std.mean(axis=0).round(6)}")
print(f"     표준편차: {X_std.std(axis=0).round(6)}")

# ── 2-2. MinMaxScaler
mm = MinMaxScaler(feature_range=(0, 1))
X_mm = mm.fit_transform(X)
print(f"\n  ② MinMaxScaler (0~1 범위):")
print(X_mm.round(3))
print(f"     최솟값: {X_mm.min(axis=0)}")
print(f"     최댓값: {X_mm.max(axis=0)}")

# ── 2-3. RobustScaler (이상치에 강건)
# 이상치가 포함된 데이터
X_outlier = X.copy()
X_outlier[0, 0] = 100000  # 극단적 이상치 추가
rb = RobustScaler()
X_rb = rb.fit_transform(X_outlier)
print(f"\n  ③ RobustScaler (이상치에 강건, 중앙값/IQR 기반):")
print(X_rb.round(3))

# ── 핵심 원칙 확인
print(f"\n  ⚠ 핵심 원칙: fit은 훈련 데이터로만!")
print(f"    - 훈련 데이터: scaler.fit_transform(X_train)")
print(f"    - 테스트 데이터: scaler.transform(X_test)  ← fit 없음!")

# ──────────────────────────────────────────────
#  3. 범주형 인코딩
# ──────────────────────────────────────────────
print("\n[3] 범주형 인코딩")

# 샘플 범주형 데이터
df_cat = pd.DataFrame({
    "grade": ["중학교", "고등학교", "대학교", "대학원", "고등학교", "대학교"],
    "city":  ["서울", "부산", "대구", "서울", "인천", "부산"],
    "gender": ["M", "F", "M", "F", "M", "F"],
})
print(f"  원본:\n{df_cat}")

# ── 3-1. Label Encoding (순서 있는 범주)
print(f"\n  ① Label Encoding (순서 있는 범주: 학력)")
le = LabelEncoder()
df_cat["grade_enc"] = le.fit_transform(df_cat["grade"])
print(f"     클래스: {le.classes_}")
print(f"     인코딩 결과: {df_cat['grade_enc'].values}")

# ── 3-2. One-Hot Encoding (순서 없는 범주)
print(f"\n  ② One-Hot Encoding (순서 없는 범주: 도시)")
df_ohe = pd.get_dummies(df_cat, columns=["city"], drop_first=True, dtype=int)
print(f"     컬럼 추가: {[c for c in df_ohe.columns if c.startswith('city_')]}")
print(df_ohe[["city_부산","city_서울","city_인천"]].to_string())  # 일부 출력

# ── 3-3. Binary Encoding (gender)
print(f"\n  ③ Binary Encoding (이진 범주: 성별)")
df_cat["gender_enc"] = (df_cat["gender"] == "M").astype(int)
print(f"     M=1, F=0: {df_cat['gender_enc'].values}")

print("\n✅ 데이터 전처리 실습 완료!")
