"""
notebooks/generate_sample_data.py
Online Retail 데이터셋을 다운로드할 수 없는 경우
실습용 샘플 데이터를 생성합니다.
"""

import pandas as pd
import numpy as np
from pathlib import Path
import os

# 출력 디렉토리 생성
os.makedirs('data/raw', exist_ok=True)
os.makedirs('data/processed', exist_ok=True)

np.random.seed(42)

N_CUSTOMERS = 1000
N_TRANSACTIONS = 15000

# ── 고객 ID 생성
customer_ids = [f'C{str(i).zfill(5)}' for i in range(10000, 10000 + N_CUSTOMERS)]

# ── 국가 분포
countries = ['United Kingdom'] * 80 + ['Germany'] * 5 + ['France'] * 5 + \
            ['Netherlands'] * 3 + ['Australia'] * 2 + ['Other'] * 5
countries = countries[:100]

# ── 상품 목록
products = [
    ('85123A', 'WHITE HANGING HEART T-LIGHT HOLDER', 2.55),
    ('71053',  'WHITE METAL LANTERN',                 3.39),
    ('84406B', 'CREAM CUPID HEARTS COAT HANGER',      2.75),
    ('84029G', 'KNITTED UNION FLAG HOT WATER BOTTLE', 3.39),
    ('84029E', 'RED WOOLLY HOTTIE WHITE HEART',        3.39),
    ('22752',  'SET 7 BABUSHKA NESTING BOXES',         7.65),
    ('21730',  'GLASS STAR FROSTED T-LIGHT HOLDER',   4.25),
    ('22633',  'HAND WARMER UNION JACK',               1.85),
    ('22632',  'HAND WARMER RED POLKA DOT',            1.85),
    ('47566',  'PARTY BUNTING',                        5.95),
]

# ── 거래 데이터 생성
rows = []
start_date = pd.Timestamp('2023-01-01')
end_date   = pd.Timestamp('2023-12-31')
date_range = (end_date - start_date).days

for _ in range(N_TRANSACTIONS):
    cust = np.random.choice(customer_ids,
                            p=np.random.dirichlet(np.ones(N_CUSTOMERS)))
    prod_idx = np.random.randint(0, len(products))
    stock_code, desc, unit_price = products[prod_idx]

    inv_date = start_date + pd.Timedelta(days=np.random.randint(0, date_range))
    quantity  = np.random.randint(1, 20)
    country   = np.random.choice(countries)

    rows.append({
        'InvoiceNo':   f'INV{np.random.randint(500000, 599999)}',
        'StockCode':   stock_code,
        'Description': desc,
        'Quantity':    quantity,
        'InvoiceDate': inv_date,
        'UnitPrice':   unit_price,
        'CustomerID':  cust,
        'Country':     country,
    })

# ── 취소 거래 약 5% 추가
n_cancel = int(N_TRANSACTIONS * 0.05)
for _ in range(n_cancel):
    cust = np.random.choice(customer_ids)
    prod_idx = np.random.randint(0, len(products))
    stock_code, desc, unit_price = products[prod_idx]
    inv_date = start_date + pd.Timedelta(days=np.random.randint(0, date_range))

    rows.append({
        'InvoiceNo':   f'C{np.random.randint(500000, 599999)}',
        'StockCode':   stock_code,
        'Description': desc,
        'Quantity':    -np.random.randint(1, 10),
        'InvoiceDate': inv_date,
        'UnitPrice':   unit_price,
        'CustomerID':  cust,
        'Country':     np.random.choice(countries),
    })

df = pd.DataFrame(rows)
df = df.sort_values('InvoiceDate').reset_index(drop=True)

# ── 결측치 약 3% 추가 (CustomerID)
missing_idx = np.random.choice(df.index,
                                size=int(len(df) * 0.03),
                                replace=False)
df.loc[missing_idx, 'CustomerID'] = None

# ── 저장
output_path = 'data/raw/online_retail.xlsx'
df.to_excel(output_path, index=False)
print(f'샘플 데이터 생성 완료: {output_path}')
print(f'  - 총 거래 건수: {len(df):,}')
print(f'  - 고객 수: {df["CustomerID"].nunique():,}')
print(f'  - 기간: {df["InvoiceDate"].min().date()} ~ '
      f'{df["InvoiceDate"].max().date()}')
print(f'  - 취소 거래: {df["InvoiceNo"].str.startswith("C").sum():,}건')
