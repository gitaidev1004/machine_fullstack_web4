"""
notebooks/07_rfm_features.py
전처리된 거래 데이터에서 고객 단위 RFM 특성 추출
R: Recency  — 마지막 구매 후 경과 일수
F: Frequency — 기간 내 고유 거래 횟수
M: Monetary  — 기간 내 총 구매 금액
실행 전: notebooks/06_preprocessing.py 먼저 실행 필요
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
import os
from datetime import timedelta

matplotlib.rcParams['axes.unicode_minus'] = False
try:
    matplotlib.rcParams['font.family'] = 'Malgun Gothic'
except Exception:
    pass

os.makedirs('data/processed', exist_ok=True)
os.makedirs('notebooks', exist_ok=True)

# ── 1. 데이터 로드
DATA_PATH = 'data/processed/clean_retail.csv'
if not os.path.exists(DATA_PATH):
    print(f'[오류] {DATA_PATH} 파일이 없습니다.')
    print('먼저 notebooks/06_preprocessing.py 를 실행하세요.')
    exit(1)

df = pd.read_csv(DATA_PATH, parse_dates=['InvoiceDate'])
print(f'전처리 데이터 로드: {df.shape[0]:,}행')

# ── 2. 기준 날짜 설정 (마지막 거래일 + 1일)
snapshot_date = df['InvoiceDate'].max() + timedelta(days=1)
print(f'기준 날짜(Snapshot Date): {snapshot_date.date()}')

# ── 3. 고객 기본 정보 집계
customer_info = df.groupby('CustomerID').agg(
    country    = ('Country', lambda x: x.mode()[0]),
    first_order= ('InvoiceDate', 'min'),
    last_order = ('InvoiceDate', 'max'),
).reset_index()

# ── 4. RFM 집계
rfm = df.groupby('CustomerID').agg(
    recency  = ('InvoiceDate',
                lambda x: (snapshot_date - x.max()).days),
    frequency= ('InvoiceNo', 'nunique'),   # 고유 거래 횟수
    monetary = ('TotalPrice', 'sum'),
).reset_index()

rfm['monetary'] = rfm['monetary'].round(2)
print(f'\nRFM 집계 완료: {len(rfm):,}명의 고객')

# ── 5. 기초 통계 확인
print('\n=== RFM 기초 통계 ===')
print(rfm[['recency', 'frequency', 'monetary']].describe().round(2).to_string())

# ── 6. 이상치 제거 (상위 1% 제거)
print('\n=== 이상치 제거 (상위 1%) ===')
for col in ['recency', 'frequency', 'monetary']:
    q99    = rfm[col].quantile(0.99)
    n_out  = (rfm[col] > q99).sum()
    rfm    = rfm[rfm[col] <= q99]
    print(f'  {col:10s}: 상위 1% 기준값={q99:.2f}, 제거 {n_out}명')

print(f'\n이상치 제거 후: {len(rfm):,}명')

# ── 7. RFM 점수 계산 (1~5점, 5분위수 기준)
# Recency: 낮을수록 좋으므로 역방향 점수
rfm['r_score'] = pd.qcut(rfm['recency'],  q=5, labels=[5, 4, 3, 2, 1])
rfm['f_score'] = pd.qcut(rfm['frequency'].rank(method='first'),
                          q=5, labels=[1, 2, 3, 4, 5])
rfm['m_score'] = pd.qcut(rfm['monetary'].rank(method='first'),
                          q=5, labels=[1, 2, 3, 4, 5])

rfm['r_score'] = rfm['r_score'].astype(int)
rfm['f_score'] = rfm['f_score'].astype(int)
rfm['m_score'] = rfm['m_score'].astype(int)
rfm['rfm_score'] = rfm['r_score'] + rfm['f_score'] + rfm['m_score']

print('\n=== RFM 점수 분포 ===')
print(f'종합 점수 범위: {rfm["rfm_score"].min()} ~ {rfm["rfm_score"].max()}')
print(f'평균 점수: {rfm["rfm_score"].mean():.2f}')

# ── 8. RFM 분포 시각화
fig, axes = plt.subplots(2, 3, figsize=(15, 9))

for ax, col, title, color in zip(
    axes.flatten()[:3],
    ['recency', 'frequency', 'monetary'],
    ['Recency (일)', 'Frequency (회)', 'Monetary (파운드)'],
    ['#E74C3C', '#3498DB', '#2ECC71']
):
    ax.hist(rfm[col], bins=40, color=color, alpha=0.8, edgecolor='white')
    ax.axvline(rfm[col].median(), color='black', linestyle='--',
               linewidth=1.5, label=f'중앙값: {rfm[col].median():.1f}')
    ax.set_title(f'{title} 분포')
    ax.set_xlabel(title)
    ax.set_ylabel('고객 수')
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)

# RFM 점수 분포
for ax, col, title, color in zip(
    axes.flatten()[3:],
    ['r_score', 'f_score', 'm_score'],
    ['R 점수', 'F 점수', 'M 점수'],
    ['#E74C3C', '#3498DB', '#2ECC71']
):
    score_counts = rfm[col].value_counts().sort_index()
    ax.bar(score_counts.index, score_counts.values,
           color=color, alpha=0.8, edgecolor='white')
    ax.set_title(f'{title} 분포')
    ax.set_xlabel(title)
    ax.set_ylabel('고객 수')
    ax.set_xticks([1, 2, 3, 4, 5])
    ax.grid(True, alpha=0.3, axis='y')
    for x, y in zip(score_counts.index, score_counts.values):
        ax.text(x, y + 2, str(y), ha='center', fontsize=9)

plt.suptitle('RFM 특성 분포', fontsize=14, fontweight='bold')
plt.tight_layout()
rfm_path = 'notebooks/rfm_distribution.png'
plt.savefig(rfm_path, dpi=150, bbox_inches='tight')
plt.show()
print(f'\nRFM 분포 저장: {rfm_path}')

# ── 9. 저장
OUTPUT_PATH = 'data/processed/rfm_features.csv'
rfm.to_csv(OUTPUT_PATH, index=False)
print(f'\nRFM 데이터 저장: {OUTPUT_PATH}')
print(f'컬럼: {rfm.columns.tolist()}')
print(f'\n다음 단계: python notebooks/02_kmeans_optimal_k.py')
