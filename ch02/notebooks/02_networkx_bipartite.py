import networkx as nx
import matplotlib.pyplot as plt
from networkx.algorithms import bipartite

# 이분 그래프 생성
B = nx.Graph()

# 사용자 노드 추가 (bipartite=0)
users = ['user_1', 'user_2', 'user_3', 'user_4']
B.add_nodes_from(users, bipartite=0, node_type='user')

# 상품 노드 추가 (bipartite=1)
items = ['item_A', 'item_B', 'item_C', 'item_D', 'item_E']
B.add_nodes_from(items, bipartite=1, node_type='item')

# 상호작용 엣지 추가 (사용자-상품, weight=평점)
interactions = [
    ('user_1', 'item_A', 5.0), ('user_1', 'item_B', 3.0),
    ('user_2', 'item_B', 4.0), ('user_2', 'item_C', 5.0),
    ('user_3', 'item_A', 2.0), ('user_3', 'item_D', 4.0),
    ('user_4', 'item_C', 3.0), ('user_4', 'item_E', 5.0),
]
B.add_weighted_edges_from(interactions)

# 그래프 기본 정보 출력
print(f'전체 노드 수: {B.number_of_nodes()}')
print(f'전체 엣지 수: {B.number_of_edges()}')
print(f'이분 그래프 여부: {bipartite.is_bipartite(B)}')

# 노드별 차수 분석
user_nodes = {n for n, d in B.nodes(data=True) if d['bipartite'] == 0}
item_nodes  = set(B.nodes()) - user_nodes
print(f'\n사용자 노드: {user_nodes}')
print(f'상품 노드  : {item_nodes}')

# 사용자별 구매 상품 수
for u in users:
    print(f'{u} 구매 상품 수: {B.degree(u)}')