"""
notebooks/06_pandas_ops.py
1장 1.4절 (2) Pandas 기본 처리 — 로드/필터링/집계 실습

실행: python notebooks/06_pandas_ops.py
"""
import pandas as pd
import numpy as np

print("=" * 55)
print("  Pandas 데이터 처리 심화 실습")
print("=" * 55)

# ──────────────────────────────────────────────
#  샘플 데이터 생성
# ──────────────────────────────────────────────
rng = np.random.default_rng(seed=42)
n = 50

data = {
    "customer_id":      range(1, n + 1),
    "age":              rng.integers(20, 65, size=n).tolist(),
    "gender":           rng.choice(["M", "F"], size=n).tolist(),
    "purchase_amount":  (rng.uniform(10000, 500000, size=n)).astype(int).tolist(),
    "purchase_count":   rng.integers(1, 30, size=n).tolist(),
    "category":         rng.choice(["전자", "의류", "식품", "뷰티", "스포츠"], size=n).tolist(),
    "city":             rng.choice(["서울", "부산", "대구", "인천", "광주"], size=n).tolist(),
}
df = pd.DataFrame(data)

print(f"\n  데이터 크기: {df.shape}")
print(f"  컬럼: {df.columns.tolist()}")
print(f"\n  처음 5행:\n{df.head().to_string(index=False)}")

# ──────────────────────────────────────────────
#  1. 데이터 탐색
# ──────────────────────────────────────────────
print("\n[1] 데이터 탐색")

print(f"\n  수치형 통계 요약:\n{df.describe().round(1)}")

# 범주형 분포
print(f"\n  카테고리 분포:\n{df['category'].value_counts()}")
print(f"\n  도시별 분포:\n{df['city'].value_counts()}")

# ──────────────────────────────────────────────
#  2. 필터링
# ──────────────────────────────────────────────
print("\n[2] 필터링")

# 단일 조건
high_buyers = df[df["purchase_amount"] >= 300000]
print(f"  30만원 이상 구매 고객: {len(high_buyers)}명")

# 다중 조건 (AND)
elec_male = df[(df["category"] == "전자") & (df["gender"] == "M")]
print(f"  전자 카테고리 남성 고객: {len(elec_male)}명")

# 다중 조건 (OR)
big_cities = df[(df["city"] == "서울") | (df["city"] == "부산")]
print(f"  서울 또는 부산 고객: {len(big_cities)}명")

# isin()
target_cats = df[df["category"].isin(["전자", "의류", "뷰티"])]
print(f"  전자·의류·뷰티 카테고리: {len(target_cats)}명")

# between(): 범위 필터
mid_age = df[df["age"].between(30, 45)]
print(f"  30~45세 고객: {len(mid_age)}명")

# str.contains(): 문자열 포함 (도시명 예시)
seoul_like = df[df["city"].str.contains("서울")]
print(f"  '서울' 포함 도시 고객: {len(seoul_like)}명")

# ──────────────────────────────────────────────
#  3. 집계 및 그룹 분석
# ──────────────────────────────────────────────
print("\n[3] 집계 및 그룹 분석")

# groupby + agg
cat_agg = df.groupby("category").agg(
    고객수=("customer_id", "count"),
    평균구매액=("purchase_amount", lambda x: int(x.mean())),
    총구매액=("purchase_amount", "sum"),
    평균구매횟수=("purchase_count", lambda x: round(x.mean(), 1)),
).sort_values("총구매액", ascending=False)
print(f"\n  카테고리별 집계:\n{cat_agg}")

# 다중 컬럼 groupby
gender_city = df.groupby(["gender", "city"])["purchase_amount"].agg(
    ["count", "mean"]
).round(0)
print(f"\n  성별 × 도시별 구매 분석 (일부):\n{gender_city.head(10)}")

# 피벗 테이블
pivot = pd.pivot_table(
    df,
    values="purchase_amount",
    index="gender",
    columns="category",
    aggfunc="mean",
    fill_value=0,
    margins=True,       # 합계 행/열 추가
    margins_name="전체",
)
print(f"\n  피벗 테이블 (성별×카테고리 평균 구매액):\n{pivot.round(0)}")

# ──────────────────────────────────────────────
#  4. 데이터 변환 및 파생 변수 생성
# ──────────────────────────────────────────────
print("\n[4] 데이터 변환 및 파생 변수 생성")

# 구매 등급 분류 (apply + lambda)
df["grade"] = df["purchase_amount"].apply(
    lambda x: "VIP" if x >= 400000 else ("Gold" if x >= 200000 else "Silver")
)

# 1인당 평균 구매액
df["avg_per_visit"] = (df["purchase_amount"] / df["purchase_count"]).round(0).astype(int)

# 연령대 그룹
df["age_group"] = pd.cut(
    df["age"],
    bins=[19, 29, 39, 49, 64],
    labels=["20대", "30대", "40대", "50대+"],
)

print(f"  등급 분포:\n{df['grade'].value_counts()}")
print(f"\n  연령대 분포:\n{df['age_group'].value_counts()}")
print(f"\n  1인당 평균 구매액 (상위 5):")
print(df.nlargest(5, "avg_per_visit")[["customer_id","purchase_amount","purchase_count","avg_per_visit"]].to_string(index=False))

# ──────────────────────────────────────────────
#  5. 병합 (Merge)
# ──────────────────────────────────────────────
print("\n[5] 데이터 병합 (Merge)")

# 카테고리 추가 정보 DataFrame
cat_info = pd.DataFrame({
    "category":   ["전자", "의류", "식품", "뷰티", "스포츠"],
    "discount":   [0.10,   0.15,  0.05,  0.20,   0.12],
    "department": ["IT팀", "패션팀", "식품팀", "코스메틱팀", "스포츠팀"],
})

# LEFT JOIN
merged = df.merge(cat_info, on="category", how="left")
print(f"  병합 전: {df.shape} | 병합 후: {merged.shape}")
print(f"\n  병합 결과 (처음 3행):")
print(merged[["customer_id","category","purchase_amount","discount","department"]].head(3).to_string(index=False))

# 할인 적용 후 최종 가격
merged["final_price"] = (merged["purchase_amount"] * (1 - merged["discount"])).astype(int)
print(f"\n  할인 적용 후 가격 (처음 5행):")
print(merged[["customer_id","purchase_amount","discount","final_price"]].head(5).to_string(index=False))

print("\n✅ Pandas 데이터 처리 심화 실습 완료!")
