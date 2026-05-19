"""
model/clustering/kmeans_model.py
K-Means 군집화 모델 학습 스크립트
전처리 → 최적 K 탐색 → K-Means 학습 → 레이블 부여 → 저장
실행 전: notebooks/07_rfm_features.py 먼저 실행 필요
"""

import pandas as pd
import numpy as np
import joblib
import os
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score, davies_bouldin_score

os.makedirs('model/saved', exist_ok=True)

# ── 1. 데이터 로드
DATA_PATH = 'data/processed/rfm_features.csv'
if not os.path.exists(DATA_PATH):
    print(f'[오류] {DATA_PATH} 파일이 없습니다.')
    print('먼저 notebooks/07_rfm_features.py 를 실행하세요.')
    exit(1)

df = pd.read_csv(DATA_PATH)
feature_cols = ['recency', 'frequency', 'monetary']
X = df[feature_cols].values
print(f'데이터 로드 완료: {len(df):,}명의 고객')

# ── 2. 스케일링 (K-Means는 거리 기반이므로 필수)
scaler   = StandardScaler()
X_scaled = scaler.fit_transform(X)

# ── 3. 최적 K 자동 탐색 (엘보우 + 실루엣)
print('\n최적 K 탐색 중 (K=2~8)...')
best_k    = 4     # 기본값
best_sil  = -1
results   = []

for k in range(2, 9):
    km  = KMeans(n_clusters=k, init='k-means++', n_init=10,
                 random_state=42, max_iter=300)
    lbl = km.fit_predict(X_scaled)
    sil = silhouette_score(X_scaled, lbl)
    dbi = davies_bouldin_score(X_scaled, lbl)
    results.append({'k': k, 'inertia': km.inertia_,
                    'silhouette': sil, 'dbi': dbi})
    if sil > best_sil:
        best_sil = sil
        best_k   = k
    print(f'  K={k}  Inertia={km.inertia_:8.2f}  '
          f'Silhouette={sil:.4f}  DBI={dbi:.4f}')

print(f'\n자동 선택 최적 K: {best_k}  (실루엣={best_sil:.4f})')

# ── 4. K-Means 학습 (최적 K)
# 필요에 따라 아래 OPTIMAL_K 값을 직접 지정하세요
OPTIMAL_K = best_k

km = KMeans(
    n_clusters=OPTIMAL_K,
    init='k-means++',    # K-Means++ 초기화
    n_init=20,           # 20번 시도 후 최선 선택
    max_iter=500,
    tol=1e-5,
    random_state=42,
    verbose=0,
)
km.fit(X_scaled)

labels = km.labels_
final_sil = silhouette_score(X_scaled, labels)
print(f'\n최종 모델 (K={OPTIMAL_K}):')
print(f'  Inertia    : {km.inertia_:.4f}')
print(f'  실루엣 점수: {final_sil:.4f}')
print(f'  반복 횟수  : {km.n_iter_}')

# ── 5. 군집별 RFM 프로파일 분석
df['cluster'] = labels
cluster_profile = df.groupby('cluster')[feature_cols].mean().round(2)
cluster_profile['size']     = df['cluster'].value_counts().sort_index()
cluster_profile['size_pct'] = (
    cluster_profile['size'] / len(df) * 100
).round(1)

print('\n=== 군집별 RFM 프로파일 ===')
print(cluster_profile.to_string())

# ── 6. 비즈니스 레이블 자동 부여
# 군집의 R, F, M 평균값 기준으로 자동 매핑
#   Champions    : R 낮음(최근), F 높음, M 높음
#   At Risk      : R 높음(오래됨), F 높음, M 높음
#   New Customers: R 낮음, F 낮음, M 낮음
#   Hibernating  : R 높음, F 낮음, M 낮음

def auto_label(cluster_profile: pd.DataFrame) -> dict:
    """군집 프로파일로 자동 레이블 매핑"""
    profiles = cluster_profile[feature_cols].copy()
    # 정규화 (0~1)
    profiles_norm = (profiles - profiles.min()) / (
        profiles.max() - profiles.min() + 1e-9)

    label_map = {}
    assigned  = set()

    rules = [
        # (label,              r_low, f_high, m_high)
        ('Champions',      True,  True,  True ),
        ('Loyal Customers',False, True,  True ),
        ('At Risk',        False, True,  False),
        ('Big Spenders',   False, False, True ),
        ('New Customers',  True,  False, False),
        ('Promising',      True,  False, True ),
        ('Hibernating',    False, False, False),
    ]

    for cluster_id, row in profiles_norm.iterrows():
        r_low  = row['recency']   < 0.4   # Recency 낮을수록 최근
        f_high = row['frequency'] > 0.5
        m_high = row['monetary']  > 0.5

        for label, rule_r, rule_f, rule_m in rules:
            if label in assigned:
                continue
            if rule_r == r_low and rule_f == f_high and rule_m == m_high:
                label_map[cluster_id] = label
                assigned.add(label)
                break
        else:
            # 매칭 실패 시 기본 레이블
            idx = cluster_id
            label_map[cluster_id] = f'Segment_{idx}'

    return label_map

label_map = auto_label(cluster_profile)
print(f'\n=== 자동 레이블 매핑 ===')
for cid, lbl in sorted(label_map.items()):
    print(f'  Cluster {cid} → {lbl}')

df['segment'] = df['cluster'].map(label_map)

# ── 7. 세그먼트별 최종 현황
print('\n=== 세그먼트별 고객 현황 ===')
final_summary = df.groupby('segment').agg(
    고객수     = ('CustomerID', 'count'),
    평균Recency  = ('recency',   'mean'),
    평균Frequency= ('frequency', 'mean'),
    평균Monetary = ('monetary',  'mean'),
).round(2)
print(final_summary.to_string())

# ── 8. 저장
# 군집 결과 CSV
OUTPUT_CSV = 'data/processed/rfm_clustered.csv'
df.to_csv(OUTPUT_CSV, index=False)
print(f'\n군집 결과 저장: {OUTPUT_CSV}')

# 모델 및 스케일러 저장
MODEL_PATH  = 'model/saved/kmeans_model.joblib'
SCALER_PATH = 'model/saved/kmeans_scaler.joblib'
joblib.dump(km,     MODEL_PATH,  compress=3)
joblib.dump(scaler, SCALER_PATH, compress=3)
print(f'K-Means 모델 저장: {MODEL_PATH}')
print(f'스케일러 저장    : {SCALER_PATH}')

# 레이블 맵 저장 (JSON)
import json
LABEL_MAP_PATH = 'model/saved/label_map.json'
with open(LABEL_MAP_PATH, 'w', encoding='utf-8') as f:
    json.dump({str(k): v for k, v in label_map.items()},
              f, ensure_ascii=False, indent=2)
print(f'레이블 맵 저장   : {LABEL_MAP_PATH}')

# 메타데이터 저장
from datetime import datetime
meta = {
    'model_type'     : 'KMeans',
    'optimal_k'      : OPTIMAL_K,
    'silhouette_score': round(final_sil, 4),
    'inertia'        : round(km.inertia_, 4),
    'n_customers'    : len(df),
    'label_map'      : {str(k): v for k, v in label_map.items()},
    'feature_cols'   : feature_cols,
    'trained_at'     : datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
}
META_PATH = 'model/saved/kmeans_meta.json'
with open(META_PATH, 'w', encoding='utf-8') as f:
    json.dump(meta, f, ensure_ascii=False, indent=2)
print(f'메타데이터 저장  : {META_PATH}')
print('\n모든 파일 저장 완료!')
print('다음 단계: python notebooks/04_cluster_visualization.py')
