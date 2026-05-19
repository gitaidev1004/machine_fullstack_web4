"""
notebooks/08_vip_analysis.py
Champions(VIP) 세그먼트 심층 분석
파레토 법칙 검증 + VIP vs 전체 비교 시각화
실행 전: model/clustering/kmeans_model.py 먼저 실행 필요
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
import os

matplotlib.rcParams['axes.unicode_minus'] = False
try:
    matplotlib.rcParams['font.family'] = 'Malgun Gothic'
except Exception:
    pass

os.makedirs('notebooks', exist_ok=True)

# ── 1. 데이터 로드
CLUSTERED_PATH = 'data/processed/rfm_clustered.csv'
if not os.path.exists(CLUSTERED_PATH):
    print(f'[오류] {CLUSTERED_PATH} 파일이 없습니다.')
    print('먼저 model/clustering/kmeans_model.py 를 실행하세요.')
    exit(1)

df = pd.read_csv(CLUSTERED_PATH)
print(f'데이터 로드 완료: {len(df):,}명의 고객')
print(f'\n세그먼트별 고객 수:')
print(df['segment'].value_counts().to_string())

# ── 2. VIP(Champions) 데이터 분리
vip_df = df[df['segment'] == 'Champions'].copy()
non_vip_df = df[df['segment'] != 'Champions'].copy()

print(f'\n=== Champions 현황 ===')
print(f'VIP 고객 수: {len(vip_df):,}명 ({len(vip_df)/len(df):.1%})')
print(f'VIP RFM 평균:')
print(vip_df[['recency', 'frequency', 'monetary']].mean().round(2).to_string())

# ── 3. 파레토 법칙 검증 (매출 기여도)
total_revenue = df['monetary'].sum()
seg_revenue   = df.groupby('segment')['monetary'].sum().sort_values(ascending=False)
seg_revenue_pct = (seg_revenue / total_revenue * 100).round(2)

vip_revenue = vip_df['monetary'].sum()
vip_revenue_pct = vip_revenue / total_revenue

print(f'\n=== 파레토 법칙 검증 ===')
print(f'전체 매출: £{total_revenue:,.2f}')
print(f'VIP 매출 : £{vip_revenue:,.2f} ({vip_revenue_pct:.1%})')
print(f'\n세그먼트별 매출 기여도:')
for seg, pct in seg_revenue_pct.items():
    cnt = len(df[df['segment'] == seg])
    cnt_pct = cnt / len(df) * 100
    print(f'  {seg:20s}: {pct:6.1f}% 매출  ({cnt_pct:.1f}% 고객)')

# ── 4. 시각화
fig, axes = plt.subplots(2, 3, figsize=(16, 10))
rfm_cols = ['recency', 'frequency', 'monetary']
titles   = ['Recency (일)', 'Frequency (회)', 'Monetary (파운드)']
colors   = ['#E74C3C', '#3498DB', '#2ECC71']

# 4-1~3. RFM 분포 비교: VIP vs 전체
for ax, col, title, color in zip(axes[0], rfm_cols, titles, colors):
    ax.hist(df[col], bins=30, alpha=0.4, label='전체 고객', color='gray',
            density=True)
    ax.hist(vip_df[col], bins=30, alpha=0.8, label='VIP 고객',
            color=color, density=True)
    ax.axvline(df[col].median(), color='gray', linestyle='--',
               linewidth=1, alpha=0.7)
    ax.axvline(vip_df[col].median(), color=color, linestyle='--',
               linewidth=2, label=f'VIP 중앙값: {vip_df[col].median():.1f}')
    ax.set_title(f'{title} 분포 비교')
    ax.set_xlabel(title)
    ax.set_ylabel('밀도')
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

# 4-4. 세그먼트별 매출 기여도 (파이 차트)
ax = axes[1, 0]
pie_colors = ['#E74C3C', '#3498DB', '#F39C12', '#2ECC71',
              '#9B59B6', '#1ABC9C', '#95A5A6']
wedges, texts, autotexts = ax.pie(
    seg_revenue.values,
    labels=[s[:12] for s in seg_revenue.index],
    autopct='%1.1f%%',
    colors=pie_colors[:len(seg_revenue)],
    startangle=90,
    pctdistance=0.75,
)
for autotext in autotexts:
    autotext.set_fontsize(8)
ax.set_title('세그먼트별 매출 기여도')

# 4-5. 고객 구매 빈도 vs 금액 산점도
ax = axes[1, 1]
seg_colors_map = {
    'Champions': '#E74C3C',
    'Loyal Customers': '#3498DB',
    'At Risk': '#F39C12',
    'New Customers': '#2ECC71',
    'Hibernating': '#9B59B6',
    'Big Spenders': '#1ABC9C',
    'Promising': '#E67E22',
}
for seg in df['segment'].unique():
    mask = df['segment'] == seg
    color = seg_colors_map.get(seg, '#95A5A6')
    ax.scatter(
        df[mask]['frequency'],
        df[mask]['monetary'],
        c=color, alpha=0.5, s=20, label=seg
    )
ax.set_xlabel('Frequency (구매 횟수)')
ax.set_ylabel('Monetary (총 구매 금액)')
ax.set_title('구매 빈도 vs 금액 분포')
ax.legend(fontsize=7, loc='upper left')
ax.grid(True, alpha=0.2)

# 4-6. VIP 고객의 구매 일수 분포
ax = axes[1, 2]
ax.hist(vip_df['recency'], bins=25, color='#E74C3C', alpha=0.8,
        edgecolor='white')
ax.axvline(vip_df['recency'].mean(), color='darkred', linestyle='--',
           linewidth=2, label=f'평균: {vip_df["recency"].mean():.1f}일')
ax.set_title('VIP 고객 마지막 구매 후 경과일')
ax.set_xlabel('Recency (일)')
ax.set_ylabel('VIP 고객 수')
ax.legend(fontsize=9)
ax.grid(True, alpha=0.3)

plt.suptitle('VIP(Champions) 고객 심층 분석', fontsize=14,
             fontweight='bold', y=1.01)
plt.tight_layout()
vip_path = 'notebooks/vip_analysis.png'
plt.savefig(vip_path, dpi=150, bbox_inches='tight')
plt.show()
print(f'\nVIP 분석 저장: {vip_path}')

# ── 5. VIP 성장 지표
print('\n=== VIP 고객 주요 지표 ===')
print(f'평균 구매 빈도: {vip_df["frequency"].mean():.1f}회')
print(f'평균 구매 금액: £{vip_df["monetary"].mean():,.2f}')
print(f'평균 최근 구매: {vip_df["recency"].mean():.1f}일 전')
print(f'전체 고객 대비 평균 구매 금액: '
      f'{vip_df["monetary"].mean() / df["monetary"].mean():.1f}배')
print(f'전체 고객 대비 평균 구매 빈도: '
      f'{vip_df["frequency"].mean() / df["frequency"].mean():.1f}배')

print('\n=== 분석 완료 ===')
print('VIP 고객 목록을 DB에 저장하려면 service/segmentation_service.py 를 실행하세요.')
