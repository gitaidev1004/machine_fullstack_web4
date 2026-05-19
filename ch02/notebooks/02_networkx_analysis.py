import networkx as nx

# 이전에 생성한 그래프 B 사용 (또는 다시 생성)

# 1. 연결 중심성 (Degree Centrality): 연결 엣지가 많을수록 높음
degree_centrality = nx.degree_centrality(B)
print('연결 중심성 (상위 3개):',
      sorted(degree_centrality.items(), key=lambda x: -x[1])[:3])

# 2. 매개 중심성 (Betweenness Centrality): 경로 상 핵심 노드
betweenness = nx.betweenness_centrality(B)
print('매개 중심성 (상위 3개):',
      sorted(betweenness.items(), key=lambda x: -x[1])[:3])

# 3. 인접 중심성 (Closeness Centrality): 다른 노드와 평균 거리 짧을수록 높음
closeness = nx.closeness_centrality(B)
print('인접 중심성 (상위 3개):',
      sorted(closeness.items(), key=lambda x: -x[1])[:3])

# 4. 공통 이웃 (Common Neighbors) — 협업 필터링의 핵심
common = list(nx.common_neighbors(B, 'user_1', 'user_2'))
print(f'\nuser_1 & user_2 공통 구매 상품: {common}')

# 5. Jaccard 유사도 — 공통 이웃 비율
jaccard = list(nx.jaccard_coefficient(B,
    [('user_1', 'user_2'), ('user_1', 'user_3')]))
for u, v, j in jaccard:
    print(f'Jaccard({u}, {v}): {j:.4f}')