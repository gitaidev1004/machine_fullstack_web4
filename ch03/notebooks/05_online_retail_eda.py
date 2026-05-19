"""
notebooks/05_online_retail_eda.py
Online Retail 데이터셋 탐색적 데이터 분석 (EDA)
실행 전: data/raw/online_retail.xlsx 파일 필요
         (없으면 notebooks/generate_sample_data.py 먼저 실행)
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
import seaborn as sns
import os

matplotlib.rcParams['axes.unicode_minus'] = False
try:
    matplotlib.rcParams['font.family'] = 'Malgun Gothic'
except Exception:
    pass

os.makedirs('notebooks', exist_ok=True)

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
print(f'원본 데이터 크기: {df.shape}  ({df.shape[0]:,}행 × {df.shape[1]}열)\n')

# ── 2. 기본 정보 확인
print('=== 컬럼별 데이터 타입 및 결측치 ===')
info_df = pd.DataFrame({
    'dtype'    : df.dtypes,
    'non_null' : df.notnull().sum(),
    'null_cnt' : df.isnull().sum(),
    'null_pct' : (df.isnull().mean() * 100).round(2),
})
print(info_df.to_string())

# ── 3. 수치형 통계 요약
print('\n=== 수치형 변수 통계 요약 ===')
print(df.describe().round(2).to_string())

# ── 4. 취소 거래 분석
n_cancel = df['InvoiceNo'].astype(str).str.startswith('C').sum()
print(f'\n=== 취소 거래 ===')
print(f'취소 건수: {n_cancel:,}건  ({n_cancel/len(df):.1%})')

# ── 5. 기간 및 국가 분포
print(f'\n=== 거래 기간 ===')
print(f'시작: {df["InvoiceDate"].min()}')
print(f'종료: {df["InvoiceDate"].max()}')
print(f'기간: {(df["InvoiceDate"].max() - df["InvoiceDate"].min()).days}일')

print(f'\n=== 국가별 거래 TOP 10 ===')
top_countries = df['Country'].value_counts().head(10)
print(top_countries.to_string())

# ── 6. 시각화
fig, axes = plt.subplots(2, 3, figsize=(16, 10))

# 6-1. 월별 거래 건수 추이
df['YearMonth'] = df['InvoiceDate'].dt.to_period('M')
monthly = df.groupby('YearMonth').size()
ax = axes[0, 0]
monthly.plot(kind='bar', ax=ax, color='steelblue', alpha=0.8)
ax.set_title('월별 거래 건수 추이')
ax.set_xlabel('')
ax.set_ylabel('거래 건수')
ax.tick_params(axis='x', rotation=45)
ax.grid(True, alpha=0.3, axis='y')

# 6-2. 국가별 거래 비중
ax = axes[0, 1]
top5_countries = df['Country'].value_counts().head(5)
others = pd.Series({'Others': df['Country'].value_counts().iloc[5:].sum()})
pie_data = pd.concat([top5_countries, others])
ax.pie(pie_data.values, labels=pie_data.index,
       autopct='%1.1f%%', startangle=90,
       colors=plt.cm.Set3(np.linspace(0, 1, len(pie_data))))
ax.set_title('국가별 거래 비중')

# 6-3. 수량(Quantity) 분포 (이상치 제외)
ax = axes[0, 2]
qty_clean = df[df['Quantity'].between(1, 100)]['Quantity']
ax.hist(qty_clean, bins=40, color='coral', alpha=0.8, edgecolor='white')
ax.set_title('구매 수량 분포 (1~100개)')
ax.set_xlabel('수량')
ax.set_ylabel('거래 건수')
ax.grid(True, alpha=0.3)

# 6-4. 단가(UnitPrice) 분포 (이상치 제외)
ax = axes[1, 0]
price_clean = df[df['UnitPrice'].between(0.1, 20)]['UnitPrice']
ax.hist(price_clean, bins=40, color='mediumseagreen', alpha=0.8, edgecolor='white')
ax.set_title('단가 분포 (0.1~20파운드)')
ax.set_xlabel('단가 (파운드)')
ax.set_ylabel('거래 건수')
ax.grid(True, alpha=0.3)

# 6-5. 요일별 거래 건수
ax = axes[1, 1]
df['DayOfWeek'] = df['InvoiceDate'].dt.day_name()
day_order = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday']
day_counts = df['DayOfWeek'].value_counts().reindex(day_order)
ax.bar(range(len(day_order)), day_counts.values, color='mediumpurple', alpha=0.8)
ax.set_xticks(range(len(day_order)))
ax.set_xticklabels(['월', '화', '수', '목', '금', '토', '일'])
ax.set_title('요일별 거래 건수')
ax.set_ylabel('거래 건수')
ax.grid(True, alpha=0.3, axis='y')

# 6-6. 시간대별 거래 건수
ax = axes[1, 2]
df['Hour'] = df['InvoiceDate'].dt.hour
hour_counts = df['Hour'].value_counts().sort_index()
ax.plot(hour_counts.index, hour_counts.values, 'o-',
        color='tomato', linewidth=2, markersize=6)
ax.fill_between(hour_counts.index, hour_counts.values, alpha=0.2, color='tomato')
ax.set_title('시간대별 거래 건수')
ax.set_xlabel('시간 (0~23시)')
ax.set_ylabel('거래 건수')
ax.grid(True, alpha=0.3)
ax.set_xlim(0, 23)

plt.suptitle('Online Retail 데이터셋 EDA', fontsize=14, y=1.01, fontweight='bold')
plt.tight_layout()
eda_path = 'notebooks/eda_overview.png'
plt.savefig(eda_path, dpi=150, bbox_inches='tight')
plt.show()
print(f'\nEDA 시각화 저장: {eda_path}')

# ── 7. 결측치 현황 시각화
print('\n=== EDA 완료 ===')
print(f'다음 단계: python notebooks/06_preprocessing.py')
