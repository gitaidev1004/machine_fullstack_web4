import networkx as nx
import pandas as pd

def compute_pagerank(G: nx.DiGraph,
                     alpha: float = 0.85,
                     top_k: int = 10) -> pd.DataFrame:
    """PageRank 기반 노드 중요도 계산"""
    pr = nx.pagerank(G, alpha=alpha, max_iter=100)
    df = pd.DataFrame.from_dict(pr, orient='index',
                                 columns=['pagerank'])
    df = df.sort_values('pagerank', ascending=False)
    return df.head(top_k)


def compute_hits(G: nx.DiGraph) -> tuple:
    """HITS 알고리즘: Hub(허브) & Authority(권위) 점수 계산"""
    hubs, authorities = nx.hits(G, max_iter=100, normalized=True)
    # hub: 좋은 아이템을 많이 가리키는 노드 (큐레이터 역할)
    # authority: 많은 허브에 의해 가리켜지는 노드 (핵심 아이템)
    top_hubs = sorted(hubs.items(), key=lambda x: -x[1])[:5]
    top_auth = sorted(authorities.items(), key=lambda x: -x[1])[:5]
    print('Top Hub 노드 (큐레이터):', top_hubs)
    print('Top Authority 노드 (핵심 아이템):', top_auth)
    return hubs, authorities


if __name__ == '__main__':
    # 상품 클릭 흐름 방향 그래프
    G = nx.DiGraph()
    G.add_edges_from([
        ('item_A', 'item_B'), ('item_B', 'item_C'),
        ('item_A', 'item_C'), ('item_D', 'item_A'),
        ('item_E', 'item_A'), ('item_E', 'item_B'),
    ])
    print(compute_pagerank(G))
    compute_hits(G)