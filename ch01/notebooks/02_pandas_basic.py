"""
notebooks/02_pandas_basic.py
1장 1.3절 (2)-② Pandas — 데이터프레임 처리 기초 실습

실행: python notebooks/02_pandas_basic.py
"""
import pandas as pd
import numpy as np

print("=" * 50)
print("  Pandas 기초 실습")
print("=" * 50)

# ──────────────────────────────────────────────
#  1. DataFrame 생성
# ──────────────────────────────────────────────
print("\n[1] DataFrame 생성")

# 딕셔너리로 생성
data = {
    "customer_id": range(1, 8),
    "name":        ["홍길동", "김영희", "이철수", "박민수", "최지영", "강동원", "윤서연"],
    "age":         [28, 34, 45, 23, 38, 52, 29],
    "gender":      ["M", "F", "M", "M", "F", "M", "F"],
    "purchase":    [120000, 85000, 320000, 45000, 210000, 180000, 95000],
    "category":    ["전자", "의류", "전자", "식품", "전자", "의류", "식품"],
}
df = pd.DataFrame(data)

print(f"  크기: {df.shape}  (행 수, 열 수)")
print(f"  컬럼: {df.columns.tolist()}")
print("\n  처음 5행:")
print(df.head().to_string(index=False))

# ──────────────────────────────────────────────
#  2. 기본 정보 확인
# ──────────────────────────────────────────────
print("\n[2] 기본 정보 확인")
print("\n  df.info():")
df.info()
print("\n  df.describe() (수치형 통계 요약):")
print(df.describe().round(0))

# ──────────────────────────────────────────────
#  3. 데이터 선택 (인덱싱)
# ──────────────────────────────────────────────
print("\n[3] 데이터 선택")

# 단일 컬럼 선택
print(f"  purchase 컬럼:\n  {df['purchase'].values}")

# 복수 컬럼 선택
print(f"\n  name + purchase 컬럼:\n{df[['name', 'purchase']].to_string(index=False)}")

# loc: 레이블 기반 인덱싱
print(f"\n  df.loc[0:2, ['name','category']]:")
print(df.loc[0:2, ["name", "category"]].to_string(index=False))

# iloc: 위치 기반 인덱싱
print(f"\n  df.iloc[0:3, 1:4] (행 0~2, 열 1~3):")
print(df.iloc[0:3, 1:4].to_string(index=False))

# ──────────────────────────────────────────────
#  4. 필터링
# ──────────────────────────────────────────────
print("\n[4] 필터링")

# 단일 조건
high = df[df["purchase"] >= 150000]
print(f"  구매액 15만원 이상 ({len(high)}건):")
print(high[["name", "purchase"]].to_string(index=False))

# 다중 조건 (AND: &)
elec_high = df[(df["category"] == "전자") & (df["purchase"] >= 100000)]
print(f"\n  전자 카테고리 + 10만원 이상 ({len(elec_high)}건):")
print(elec_high[["name", "category", "purchase"]].to_string(index=False))

# isin(): 여러 값 중 포함 여부
target_cats = df[df["category"].isin(["전자", "의류"])]
print(f"\n  전자·의류 카테고리 ({len(target_cats)}건):")
print(target_cats[["name", "category"]].to_string(index=False))

# ──────────────────────────────────────────────
#  5. 집계
# ──────────────────────────────────────────────
print("\n[5] 집계")

# groupby + agg
agg = df.groupby("category")["purchase"].agg(
    건수="count",
    평균=lambda x: round(x.mean(), 0),
    합계="sum",
    최대="max",
)
print(f"  카테고리별 구매 통계:\n{agg}")

# 피벗 테이블
pivot = pd.pivot_table(
    df,
    values="purchase",
    index="gender",
    columns="category",
    aggfunc="mean",
    fill_value=0,
)
print(f"\n  성별 × 카테고리별 평균 구매액:\n{pivot.round(0)}")

# ──────────────────────────────────────────────
#  6. 데이터 변환
# ──────────────────────────────────────────────
print("\n[6] 데이터 변환")

# 새 컬럼 추가
df["purchase_grade"] = df["purchase"].apply(
    lambda x: "VIP" if x >= 200000 else ("일반" if x >= 100000 else "저빈도")
)
print("  구매 등급 컬럼 추가:")
print(df[["name", "purchase", "purchase_grade"]].to_string(index=False))

# 문자열 처리
df["name_len"] = df["name"].str.len()
print(f"\n  이름 길이 컬럼 추가: {df['name_len'].values}")

# 정렬
sorted_df = df.sort_values("purchase", ascending=False)
print("\n  구매액 내림차순 정렬:")
print(sorted_df[["name", "purchase"]].to_string(index=False))

# ──────────────────────────────────────────────
#  7. CSV 저장 및 로드
# ──────────────────────────────────────────────
print("\n[7] CSV 저장 및 로드")
import os
os.makedirs("data/raw", exist_ok=True)

df.to_csv("data/raw/customers.csv", index=False, encoding="utf-8-sig")
print("  저장 완료: data/raw/customers.csv")

loaded = pd.read_csv("data/raw/customers.csv", encoding="utf-8-sig")
print(f"  로드 완료: {loaded.shape}")

print("\n✅ Pandas 기초 실습 완료!")
