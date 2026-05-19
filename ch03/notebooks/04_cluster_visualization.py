"""
notebooks/04_cluster_visualization.py
K-Means 군집 결과 시각화
PCA 2D 산점도 + RFM 레이더 차트
실행 전: model/clustering/kmeans_model.py 먼저 실행 필요
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
import matplotlib.patches as mpatches
import os
from sklearn.decomposition import PCA
import joblib

matplotlib.rcParams['axes.unicode_minus'] = False
try:
    matplotlib.rcParams['font.family'] = 'Malgun Gothic'
except Exception:
    pass

os.makedirs('notebooks', exist_ok=True)

# ── 1. 군집 결과 및 모델 로드
CLUSTERED_PATH = 'data/processed/rfm_clustered.csv'
SCALER_PATH    = 'model/saved/kmeans_scaler.joblib'

if not os.path.exists(CLUSTERED_PATH):
    print(f'[오류] {CLUSTERED_PATH} 파일이 없습니다.')
    print('먼저 model/clustering/kmeans_model.py 를 실행하세요.')
    exit(1)

df     = pd.read_csv(CLUSTERED_PATH)
scaler = joblib.load(SCALER_PATH)

feature_cols = ['recency', 'frequency', 'monetary']
X_scaled     = scaler.transform(df[feature_cols].values)

print(f'데이터 로드 완료: {len(df)}명의 고객')
print(f'세그먼트 분포:\n{df["segment"].value_counts().to_string()}\n')

# ── 2. 군집별 색상 및 마커 설정
SEGMENT_STYLES = {
    'Champions':     {'color': '#E74C3C', 'marker': 'o'},
    'Loyal Customers': {'color': '#3498DB', 'marker': 's'},
    'At Risk':       {'color': '#F39C12', 'marker': '^'},
    'New Customers': {'color': '#2ECC71', 'marker': 'D'},
    'Hibernating':   {'color': '#9B59B6', 'marker': 'v'},
    'Big Spenders':  {'color': '#1ABC9C', 'marker': 'P'},
    'Promising':     {'color': '#E67E22', 'marker': '*'},
}

segments = df['segment'].unique()
colors   = [SEGMENT_STYLES.get(s, {'color': '#95A5A6'})['color'] for s in segments]

# ── 3. PCA로 2차원 압축
pca  = PCA(n_components=2, random_state=42)
X_2d = pca.fit_transform(X_scaled)
explained = pca.explained_variance_ratio_
print(f'PCA 설명 분산 비율: PC1={explained[0]:.2%}, PC2={explained[1]:.2%}')
print(f'총 설명 분산      : {explained.sum():.2%}')

# ── 4. 그림 1: PCA 산점도
fig, axes = plt.subplots(1, 2, figsize=(16, 6))

for seg in sorted(df['segment'].unique()):
    style = SEGMENT_STYLES.get(seg, {'color': '#95A5A6', 'marker': 'o'})
    mask  = df['segment'] == seg
    axes[0].scatter(
        X_2d[mask, 0], X_2d[mask, 1],
        c=style['color'],
        marker=style['marker'],
        label=f'{seg} (n={mask.sum()})',
        alpha=0.6,
        s=35,
        edgecolors='none',
    )

axes[0].set_title('PCA 기반 고객 세그먼트 시각화', fontsize=12)
axes[0].set_xlabel(f'PC1 ({explained[0]:.1%} 설명)', fontsize=10)
axes[0].set_ylabel(f'PC2 ({explained[1]:.1%} 설명)', fontsize=10)
axes[0].legend(loc='upper right', fontsize=8, framealpha=0.8)
axes[0].grid(True, alpha=0.2)

# ── 5. 그림 2: RFM 레이더 차트
cluster_means      = df.groupby('segment')[feature_cols].mean()
cluster_means_norm = (
    (cluster_means - cluster_means.min()) /
    (cluster_means.max() - cluster_means.min() + 1e-9)
)

N       = len(feature_cols)
angles  = np.linspace(0, 2 * np.pi, N, endpoint=False).tolist()
angles += angles[:1]  # 닫힌 폴리곤을 위해 첫 각도 반복

labels_r = ['Recency\n(낮을수록 좋음)', 'Frequency\n(높을수록 좋음)',
            'Monetary\n(높을수록 좋음)']

ax_radar = axes[1]
ax_radar.set_theta_offset(np.pi / 2)
ax_radar.set_theta_direction(-1)
ax_radar = plt.subplot(1, 2, 2, polar=True)

for seg, row in cluster_means_norm.iterrows():
    style  = SEGMENT_STYLES.get(seg, {'color': '#95A5A6'})
    values = row.tolist() + row.tolist()[:1]
    ax_radar.plot(angles, values, 'o-', linewidth=2,
                  color=style['color'], label=seg)
    ax_radar.fill(angles, values, alpha=0.08, color=style['color'])

ax_radar.set_xticks(angles[:-1])
ax_radar.set_xticklabels(labels_r, fontsize=9)
ax_radar.set_yticklabels([])
ax_radar.set_title('군집별 RFM 레이더 차트\n(정규화된 값)', fontsize=11, pad=20)
ax_radar.legend(loc='upper right', bbox_to_anchor=(1.35, 1.15), fontsize=8)
ax_radar.set_theta_offset(np.pi / 2)
ax_radar.set_theta_direction(-1)
ax_radar.grid(True, alpha=0.4)

plt.tight_layout()
out_path = 'notebooks/cluster_visualization.png'
plt.savefig(out_path, dpi=150, bbox_inches='tight')
plt.show()
print(f'\n시각화 저장: {out_path}')

# ── 6. 군집별 RFM 프로파일 출력
print('\n=== 군집별 RFM 평균 프로파일 ===')
profile = df.groupby('segment')[feature_cols].agg(['mean', 'median', 'std'])
profile.columns = ['_'.join(c) for c in profile.columns]
print(profile.round(2).to_string())

# ── 7. 군집 크기 막대 그래프
fig2, ax2 = plt.subplots(figsize=(8, 4))
seg_counts = df['segment'].value_counts().sort_values(ascending=False)
bar_colors = [SEGMENT_STYLES.get(s, {'color': '#95A5A6'})['color']
              for s in seg_counts.index]

bars = ax2.bar(seg_counts.index, seg_counts.values,
               color=bar_colors, edgecolor='white', linewidth=1.2)

for bar, count in zip(bars, seg_counts.values):
    ax2.text(bar.get_x() + bar.get_width() / 2,
             bar.get_height() + 5,
             f'{count}\n({count/len(df):.1%})',
             ha='center', va='bottom', fontsize=9)

ax2.set_xlabel('세그먼트', fontsize=11)
ax2.set_ylabel('고객 수', fontsize=11)
ax2.set_title('세그먼트별 고객 수 분포', fontsize=12)
ax2.grid(True, alpha=0.3, axis='y')
plt.xticks(rotation=20, ha='right')
plt.tight_layout()
seg_path = 'notebooks/segment_distribution.png'
plt.savefig(seg_path, dpi=150, bbox_inches='tight')
plt.show()
print(f'세그먼트 분포 저장: {seg_path}')
