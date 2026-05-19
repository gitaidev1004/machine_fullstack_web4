"""
notebooks/06_preprocessing.py
Online Retail 데이터 전처리
결측치 제거 → 취소 거래 제거 → 이상치 제거 → 총금액 컬럼 추가
실행 전: data/raw/online_retail.xlsx 파일 필요
"""

import pandas as pd
import numpy as np
import os

os.makedirs('data/processed', exist_ok=True)

# ── 1. 데이터 로드
DATA_PATH = 'data/raw/online_retail.xlsx'
if not os.path.exists(DATA_PATH):
    print(f'[안내] {DATA_PATH} 파일이 없습니다.')
    print('샘플 데이터를 생성합니다...')
    import subprocess, sys
    subprocess.run([sys.executable, 'notebooks/generate_sample_data.py'])

print('데이터 로드 중...')
df = pd.read_excel(DATA_PATH, dtype={'CustomerID': str})
df['InvoiceDate'] = pd.to_datetime(df['InvoiceDate'])
print(f'[Step 0] 원본 데이터: {df.shape[0]:,}행 × {df.shape[1]}열')

# ── Step 1: CustomerID 결측치 제거
# CustomerID가 없으면 RFM 집계 불가
n_before = len(df)
df = df.dropna(subset=['CustomerID'])
n_after = len(df)
print(f'[Step 1] CustomerID 결측 제거: {n_before:,} → {n_after:,}행 '
      f'(제거 {n_before - n_after:,}건)')

# ── Step 2: 취소 거래 제거
# InvoiceNo가 'C'로 시작하는 거래는 취소(Cancellation)
n_before = len(df)
df = df[~df['InvoiceNo'].astype(str).str.startswith('C')]
n_after = len(df)
print(f'[Step 2] 취소 거래 제거: {n_before:,} → {n_after:,}행 '
      f'(제거 {n_before - n_after:,}건)')

# ── Step 3: 이상치 제거
# 수량(Quantity): 0 이하 제거
n_before = len(df)
df = df[df['Quantity'] > 0]
print(f'[Step 3a] 수량 <= 0 제거: {n_before:,} → {len(df):,}행')

# 단가(UnitPrice): 0 이하 제거 (서비스 요금 등 제외)
n_before = len(df)
df = df[df['UnitPrice'] > 0]
print(f'[Step 3b] 단가 <= 0 제거: {n_before:,} → {len(df):,}행')

# 수량 상위 0.1% 제거 (기업 대량 구매 등 극단값)
q999 = df['Quantity'].quantile(0.999)
n_before = len(df)
df = df[df['Quantity'] <= q999]
print(f'[Step 3c] 수량 상위 0.1% 제거 (>{q999:.0f}): '
      f'{n_before:,} → {len(df):,}행')

# ── Step 4: 총 금액 컬럼 추가
df['TotalPrice'] = (df['Quantity'] * df['UnitPrice']).round(4)

# ── Step 5: Description 공백 정리
df['Description'] = df['Description'].str.strip()

# ── Step 6: 중복 제거
n_before = len(df)
df = df.drop_duplicates()
print(f'[Step 4] 중복 제거: {n_before:,} → {len(df):,}행')

# ── 결과 요약
print(f'\n=== 전처리 완료 ===')
print(f'최종 데이터: {df.shape[0]:,}행 × {df.shape[1]}열')
print(f'고객 수    : {df["CustomerID"].nunique():,}명')
print(f'거래 건수  : {df["InvoiceNo"].nunique():,}건')
print(f'기간       : {df["InvoiceDate"].min().date()} ~ '
      f'{df["InvoiceDate"].max().date()}')
print(f'총 매출    : £{df["TotalPrice"].sum():,.2f}')

# ── 저장
OUTPUT_PATH = 'data/processed/clean_retail.csv'
df.to_csv(OUTPUT_PATH, index=False)
print(f'\n저장 완료: {OUTPUT_PATH}')
print(f'다음 단계: python notebooks/07_rfm_features.py')
