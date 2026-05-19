"""
notebooks/03_hierarchical_clustering.py
계층적 군집화(Hierarchical Clustering) 실습
덴드로그램으로 최적 군집 수 시각화
실행 전: notebooks/07_rfm_features.py 먼저 실행 필요
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib
import os
from scipy.cluster.hierarchy import dendrogram, linkage, fcluster
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score

matplotlib.rcParams['axes.unicode_minus'] = False
try:
    matplotlib.rcParams['font.family'] = 'Malgun Gothic'
except Exception:
    pass

os.makedirs('notebooks', exist_ok=True)

# ── 1. 데이터 로드
DATA_PATH = 'data/processed/rfm_features.csv'
if not os.path.exists(DATA_PATH):
    print(f'[오류] {DATA_PATH} 파일이 없습니다.')
    print('먼저 notebooks/07_rfm_features.py 를 실행하세요.')
    exit(1)

df = pd.read_csv(DATA_PATH)
X  = df[['recency', 'frequency', 'monetary']].values
print(f'데이터 로드 완료: {X.shape[0]}명의 고객')

# ── 2. 스케일링
scaler   = StandardScaler()
X_scaled = scaler.fit_transform(X)

# ── 3. 대용량 데이터 처리: 샘플링
MAX_SAMPLES = 2000
if len(X_scaled) > MAX_SAMPLES:
    np.random.seed(42)
    idx      = np.random.choice(len(X_scaled), MAX_SAMPLES, replace=False)
    X_sample = X_scaled[idx]
    print(f'샘플링 적용: {len(X_scaled)} → {MAX_SAMPLES}개')
else:
    X_sample = X_scaled
    print(f'전체 데이터 사용: {len(X_sample)}개')

# ── 4. 연결(Linkage) 계산
# method='ward': 군집 내 분산을 최소화하는 Ward 방법 (가장 일반적)
print('\n계층적 군집화 계산 중...')
Z = linkage(X_sample, method='ward', metric='euclidean')
print('계산 완료')

# ── 5. 덴드로그램 시각화
fig, axes = plt.subplots(1, 2, figsize=(16, 6))

# 전체 덴드로그램 (최근 30개 병합만 표시)
dendrogram(
    Z,
    ax=axes[0],
    truncate_mode='lastp',
    p=30,
    leaf_font_size=9,
    show_contracted=True,
    color_threshold=0.7 * max(Z[:, 2]),
)
axes[0].set_title('계층적 군집화 덴드로그램 (축약)', fontsize=12)
axes[0].set_xlabel('데이터 인덱스 또는 군집 크기', fontsize=10)
axes[0].set_ylabel('병합 거리 (Ward 연결)', fontsize=10)

# 절단선 후보 시각화
cut_heights = sorted(Z[:, 2], reverse=True)[:10]
for i, (n_cut, color, style) in enumerate([
    (3, 'red',    '--'),
    (4, 'orange', '-.'),
    (5, 'blue',   ':'),
]):
    # n_cut개 군집을 만드는 절단 높이
    cut_h = Z[-(n_cut - 1), 2] + 0.01
    axes[0].axhline(y=cut_h, color=color, linestyle=style,
                    linewidth=1.5, label=f'K={n_cut} 절단선')
axes[0].legend(fontsize=9)

# 실루엣 점수 비교 (K=2~7)
k_list    = list(range(2, 8))
sil_list  = []

for k in k_list:
    labels = fcluster(Z, t=k, criterion='maxclust')
    sil    = silhouette_score(X_sample, labels)
    sil_list.append(sil)
    print(f'  K={k}  실루엣={sil:.4f}  분포={np.bincount(labels)}')

axes[1].bar(k_list, sil_list, color='steelblue', alpha=0.8, edgecolor='navy')
best_k = k_list[np.argmax(sil_list)]
axes[1].axvline(x=best_k, color='red', linestyle='--',
                linewidth=1.5, label=f'최적 K={best_k}')
axes[1].set_xlabel('군집 수 K', fontsize=11)
axes[1].set_ylabel('실루엣 점수', fontsize=11)
axes[1].set_title('계층적 군집화: K별 실루엣 점수', fontsize=12)
axes[1].legend(fontsize=10)
axes[1].grid(True, alpha=0.3, axis='y')
for k, s in zip(k_list, sil_list):
    axes[1].text(k, s + 0.005, f'{s:.3f}', ha='center', fontsize=9)

plt.tight_layout()
out_path = 'notebooks/dendrogram.png'
plt.savefig(out_path, dpi=150, bbox_inches='tight')
plt.show()
print(f'\n덴드로그램 저장: {out_path}')

# ── 6. 최적 K로 최종 레이블 생성
print(f'\n=== 최적 K={best_k} 기준 최종 군집 결과 ===')
final_labels = fcluster(Z, t=best_k, criterion='maxclust')
final_sil    = silhouette_score(X_sample, final_labels)
print(f'실루엣 점수  : {final_sil:.4f}')
print(f'군집 크기 분포: {np.bincount(final_labels)}')

# ── 7. K-Means 결과와 비교 안내
print('\n=== K-Means 결과와 비교 방법 ===')
print('1. notebooks/02_kmeans_optimal_k.py 를 실행하여 K-Means의 최적 K를 확인합니다.')
print('2. 두 방법의 실루엣 점수를 비교합니다.')
print('3. 더 높은 실루엣 점수 또는 비즈니스 해석이 용이한 결과를 선택합니다.')
print(f'\n계층적 군집화 최적 K={best_k}, 실루엣={final_sil:.4f}')
