import numpy as np
import pandas as pd
import networkx as nx
from node2vec import Node2Vec
from sklearn.metrics.pairwise import cosine_similarity
import joblib

# 1. 사용자-상품 이분 그래프 구성
interactions = pd.DataFrame({
    'user_id': [1, 1, 2, 2, 3, 3, 4, 4, 5],
    'item_id': [101, 102, 102, 103, 101, 104, 103, 105, 101],
    'rating':  [5.0, 3.0, 4.0, 5.0, 2.0, 4.0, 3.0, 5.0, 4.0],
})

G = nx.Graph()
# 노드명 앞에 'u_'/'i_' 접두사로 사용자/상품 구분
for _, row in interactions.iterrows():
    u = f"u_{int(row['user_id'])}"
    i = f"i_{int(row['item_id'])}"
    G.add_edge(u, i, weight=row['rating'])

print(f'노드: {G.number_of_nodes()}, 엣지: {G.number_of_edges()}')

# 2. Node2Vec 모델 학습
node2vec = Node2Vec(
    G,
    dimensions=64,    # 임베딩 벡터 차원
    walk_length=20,   # 랜덤 워크 길이
    num_walks=100,    # 노드당 워크 수
    p=1,              # 복귀 파라미터
    q=1,              # 탐색 파라미터
    workers=4,        # 병렬 처리 워커 수
    seed=42
)

# Word2Vec 방식으로 임베딩 학습
model = node2vec.fit(
    window=10,
    min_count=1,
    batch_words=4
)

# 3. 임베딩 벡터 추출
user_nodes = [n for n in G.nodes() if n.startswith('u_')]
item_nodes  = [n for n in G.nodes() if n.startswith('i_')]

# 특정 노드의 임베딩 벡터
emb_u1 = model.wv['u_1']
print(f'user_1 임베딩 shape: {emb_u1.shape}')
print(f'user_1 임베딩 (첫 5차원): {emb_u1[:5]}')

# 4. 유사한 노드 검색
similar_to_u1 = model.wv.most_similar('u_1', topn=5)
print('\nuser_1과 가장 유사한 노드:')
for node, score in similar_to_u1:
    node_type = '사용자' if node.startswith('u_') else '상품'
    print(f'  {node} ({node_type}): 유사도 {score:.4f}')

# 5. 모델 저장
model.wv.save_word2vec_format('model/saved/node2vec.bin', binary=True)
print('Node2Vec 모델 저장 완료')