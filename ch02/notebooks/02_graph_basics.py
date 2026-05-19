import numpy as np
import networkx as nx

# 인접 행렬로 그래프 생성 (5개 노드)
# 0: 사용자A, 1: 사용자B, 2: 상품X, 3: 상품Y, 4: 상품Z
adj_matrix = np.array([
    [0, 1, 1, 0, 0],  # 사용자A: 사용자B와 친구, 상품X 구매
    [1, 0, 0, 1, 1],  # 사용자B: 사용자A와 친구, 상품Y·Z 구매
    [1, 0, 0, 0, 0],  # 상품X: 사용자A가 구매
    [0, 1, 0, 0, 0],  # 상품Y: 사용자B가 구매
    [0, 1, 0, 0, 0],  # 상품Z: 사용자B가 구매
])

# numpy 인접 행렬 → NetworkX 그래프
G = nx.from_numpy_array(adj_matrix)
print(f'노드 수: {G.number_of_nodes()}')
print(f'엣지 수: {G.number_of_edges()}')
print(f'노드별 차수: {dict(G.degree())}')
import pandas as pd

# 엣지 리스트 형태의 데이터프레임
edges_df = pd.DataFrame({
    'source': ['user_A', 'user_B', 'user_A', 'user_B', 'user_B'],
    'target': ['user_B', 'user_A', 'item_X', 'item_Y', 'item_Z'],
    'weight': [1.0,      1.0,      3.5,      4.0,      2.5],      # 평점/구매 횟수
    'type':   ['friend', 'friend', 'purchase','purchase','purchase']
})

# 엣지 리스트 → NetworkX 방향 그래프
G_di = nx.from_pandas_edgelist(
    edges_df,
    source='source',
    target='target',
    edge_attr=['weight', 'type'],
    create_using=nx.DiGraph()
)
print(edges_df)
print(f'\n엣지 속성 예시: {G_di["user_A"]["item_X"]}')
# 기본 그래프 처리 라이브러리
pip install networkx
pip install node2vec

# 시각화 라이브러리
pip install matplotlib seaborn

# PyTorch Geometric (GNN용)
pip install torch torchvision torchaudio
pip install torch-geometric

# 유사도 계산 및 과학 연산
pip install scikit-learn scipy

# 설치 확인
python -c "import networkx as nx; print('NetworkX:', nx.__version__)"
python -c "import torch; print('PyTorch:', torch.__version__)"