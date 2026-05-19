import numpy as np
from typing import List, Dict

def precision_at_k(recommended: List, relevant: List, k: int) -> float:
    """Precision@K: 상위 K 추천 중 관련 아이템 비율"""
    recommended_k = set(recommended[:k])
    hits = len(recommended_k & set(relevant))
    return hits / k

def recall_at_k(recommended: List, relevant: List, k: int) -> float:
    """Recall@K: 전체 관련 아이템 중 상위 K에 포함된 비율"""
    if not relevant:
        return 0.0
    recommended_k = set(recommended[:k])
    hits = len(recommended_k & set(relevant))
    return hits / len(relevant)

def ndcg_at_k(recommended: List, relevant: List, k: int) -> float:
    """NDCG@K: 순위 가중치를 반영한 정규화 추천 정확도"""
    relevant_set = set(relevant)
    dcg  = sum(1/np.log2(i+2) for i, item in enumerate(recommended[:k])
               if item in relevant_set)
    idcg = sum(1/np.log2(i+2) for i in range(min(len(relevant), k)))
    return dcg / idcg if idcg > 0 else 0.0

def evaluate_all(user_recommendations: Dict[int, List],
                 user_test_items:      Dict[int, List],
                 k: int = 10) -> Dict[str, float]:
    """전체 사용자에 대한 추천 성능 평가"""
    metrics = {'precision': [], 'recall': [], 'ndcg': [], 'hit': []}
    for user_id, recs in user_recommendations.items():
        relevant = user_test_items.get(user_id, [])
        if not relevant:
            continue
        metrics['precision'].append(precision_at_k(recs, relevant, k))
        metrics['recall'].append(recall_at_k(recs, relevant, k))
        metrics['ndcg'].append(ndcg_at_k(recs, relevant, k))
        metrics['hit'].append(float(bool(set(recs[:k]) & set(relevant))))

    results = {m: float(np.mean(v)) for m, v in metrics.items()}
    print(f'--- 추천 평가 결과 (K={k}) ---')
    for m, v in results.items():
        print(f'{m:12s}: {v:.4f}')
    return results