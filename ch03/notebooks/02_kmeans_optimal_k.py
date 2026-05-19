"""
notebooks/02_kmeans_optimal_k.py
엘보우 방법과 실루엣 점수를 이용한 최적 K 탐색
실행 전: notebooks/07_rfm_features.py 먼저 실행 필요
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib
import os
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, silhouette_samples
from sklearn.preprocessing import StandardScaler

# 한글 폰트 설정 (시스템에 따라 조정)
matplotlib.rcParams['axes.unicode_minus'] = False
try:
    matplotlib.rcParams['font.family'] = 'Malgun Gothic'   # Windows
except Exception:
    try:
        matplotlib.rcParams['font.family'] = 'AppleGothic' # macOS
    except Exception:
        pass  # Linux: 기본 폰트 사용

os.makedirs('notebooks', exist_ok=True)

# ── 1. 데이터 로드
DATA_PATH = 'data/processed/rfm_features.csv'
if not os.path.exists(DATA_PATH):
    print(f'[오류] {DATA_PATH} 파일이 없습니다.')
    print('먼저 notebooks/07_rfm_features.py 를 실행하세요.')
    exit(1)

df = pd.read_csv(DATA_PATH)
feature_cols = ['recency', 'frequency', 'monetary']
X = df[feature_cols].values
print(f'데이터 로드 완료: {X.shape[0]}명의 고객')

# ── 2. 스케일링 (K-Means는 거리 기반이므로 필수)
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# ── 3. 엘보우 방법: Inertia(군집 내 분산) 계산
print('\n최적 K 탐색 중...')
inertias    = []
sil_scores  = []
K_range     = range(2, 11)

for k in K_range:
    km = KMeans(n_clusters=k, random_state=42, n_init=10)
    km.fit(X_scaled)
    inertias.append(km.inertia_)
    sil_scores.append(silhouette_score(X_scaled, km.labels_))
    print(f'  K={k:2d}  Inertia={km.inertia_:10.2f}  '
          f'Silhouette={sil_scores[-1]:.4f}')

# ── 4. 시각화: 엘보우 + 실루엣
fig, axes = plt.subplots(1, 2, figsize=(13, 4))

# 엘보우 그래프
axes[0].plot(list(K_range), inertias, 'bo-', markersize=7, linewidth=2)
axes[0].set_xlabel('군집 수 K', fontsize=11)
axes[0].set_ylabel('Inertia (군집 내 분산)', fontsize=11)
axes[0].set_title('엘보우 방법으로 최적 K 탐색', fontsize=12)
axes[0].grid(True, alpha=0.3)
for k, iner in zip(K_range, inertias):
    axes[0].annotate(f'{iner:.0f}',
                     xy=(k, iner),
                     xytext=(0, 8),
                     textcoords='offset points',
                     ha='center', fontsize=8)

# 실루엣 점수 그래프
axes[1].plot(list(K_range), sil_scores, 'rs-', markersize=7, linewidth=2)
axes[1].set_xlabel('군집 수 K', fontsize=11)
axes[1].set_ylabel('실루엣 점수', fontsize=11)
axes[1].set_title('실루엣 점수로 군집 품질 평가', fontsize=12)
axes[1].grid(True, alpha=0.3)

best_k     = list(K_range)[np.argmax(sil_scores)]
best_score = max(sil_scores)
axes[1].axvline(x=best_k, color='green', linestyle='--', alpha=0.7,
                label=f'최적 K={best_k}')
axes[1].legend(fontsize=10)

plt.tight_layout()
out_path = 'notebooks/optimal_k.png'
plt.savefig(out_path, dpi=150, bbox_inches='tight')
plt.show()
print(f'\n그래프 저장: {out_path}')

# ── 5. 최적 K 출력
print(f'\n=== 최적 K 분석 결과 ===')
print(f'최적 K (실루엣 기준): {best_k}')
print(f'최대 실루엣 점수    : {best_score:.4f}')

# ── 6. 실루엣 다이어그램 (최적 K)
km_best   = KMeans(n_clusters=best_k, random_state=42, n_init=10)
labels    = km_best.fit_predict(X_scaled)
sil_vals  = silhouette_samples(X_scaled, labels)

fig, ax = plt.subplots(figsize=(8, 5))
y_lower = 10
colors  = plt.cm.tab10(np.linspace(0, 1, best_k))

for i in range(best_k):
    cluster_sil = np.sort(sil_vals[labels == i])
    size_i      = cluster_sil.shape[0]
    y_upper     = y_lower + size_i
    ax.fill_betweenx(np.arange(y_lower, y_upper),
                     0, cluster_sil,
                     facecolor=colors[i], alpha=0.7,
                     label=f'Cluster {i} (n={size_i})')
    y_lower = y_upper + 10

ax.axvline(x=best_score, color='red', linestyle='--',
           label=f'평균 점수={best_score:.3f}')
ax.set_xlabel('실루엣 계수', fontsize=11)
ax.set_ylabel('군집별 고객', fontsize=11)
ax.set_title(f'실루엣 다이어그램 (K={best_k})', fontsize=12)
ax.legend(loc='upper right', fontsize=9)
ax.set_xlim([-0.1, 1])
plt.tight_layout()
sil_path = 'notebooks/silhouette_diagram.png'
plt.savefig(sil_path, dpi=150, bbox_inches='tight')
plt.show()
print(f'실루엣 다이어그램 저장: {sil_path}')
print(f'\n권장 사항: OPTIMAL_K = {best_k} 을 model/clustering/kmeans_model.py 에 설정하세요.')
