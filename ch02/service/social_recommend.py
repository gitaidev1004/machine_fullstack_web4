import networkx as nx
from typing import List, Tuple

def recommend_friends_jaccard(
    G: nx.Graph, user: str, top_k: int = 5
) -> List[Tuple[str, float]]:
    """Jaccard 유사도 기반 친구 추천 (공통 친구 비율)"""
    candidates = []
    already_friends = set(G.neighbors(user))
    already_friends.add(user)  # 본인 제외

    # 2-홉 이웃 (친구의 친구)만 후보로
    for friend in list(G.neighbors(user)):
        for fof in G.neighbors(friend):  # friend of friend
            if fof not in already_friends:
                candidates.append(fof)

    candidates = list(set(candidates))
    if not candidates:
        return []

    # Jaccard 유사도 계산
    pairs = [(user, c) for c in candidates]
    scores = list(nx.jaccard_coefficient(G, pairs))
    scores.sort(key=lambda x: -x[2])
    return [(v, round(s, 4)) for _, v, s in scores[:top_k]]


def recommend_friends_adamic_adar(
    G: nx.Graph, user: str, top_k: int = 5
) -> List[Tuple[str, float]]:
    """Adamic-Adar 지수: 희귀 공통 친구에 더 높은 가중치"""
    candidates = set()
    for friend in G.neighbors(user):
        for fof in G.neighbors(friend):
            if fof != user and fof not in G.neighbors(user):
                candidates.add(fof)

    pairs  = [(user, c) for c in candidates]
    scores = list(nx.adamic_adar_index(G, pairs))
    scores.sort(key=lambda x: -x[2])
    return [(v, round(s, 4)) for _, v, s in scores[:top_k]]