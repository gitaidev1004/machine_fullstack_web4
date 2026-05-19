"""
notebooks/01_similarity_demo.py
6.1절 실습 — 코사인 유사도 계산 데모
"""
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

# ──────────────────────────────────────────────
#  예시: 3차원 벡터 (실제는 수백~수천 차원)
# ──────────────────────────────────────────────
vec_dog   = np.array([[0.8,  0.6,  0.1]])   # '강아지'
vec_puppy = np.array([[0.75, 0.65, 0.1]])   # '개'
vec_car   = np.array([[0.1,  0.05, 0.9]])   # '자동차'

# 코사인 유사도 계산
sim_dd = cosine_similarity(vec_dog, vec_puppy)[0][0]
sim_dc = cosine_similarity(vec_dog, vec_car)[0][0]
sim_pc = cosine_similarity(vec_puppy, vec_car)[0][0]

print("=" * 50)
print("코사인 유사도 계산 결과")
print("=" * 50)
print(f"강아지 vs 개:      {sim_dd:.4f}  (높음 - 의미 유사)")
print(f"강아지 vs 자동차:  {sim_dc:.4f}  (낮음 - 의미 상이)")
print(f"개 vs 자동차:      {sim_pc:.4f}  (낮음 - 의미 상이)")

# ──────────────────────────────────────────────
#  여러 벡터 간 유사도 행렬
# ──────────────────────────────────────────────
print("\n유사도 행렬:")
labels = ["강아지", "개", "자동차"]
vecs = np.vstack([vec_dog, vec_puppy, vec_car])
sim_matrix = cosine_similarity(vecs)

for i, label in enumerate(labels):
    row = "  ".join([f"{sim_matrix[i][j]:.4f}" for j in range(len(labels))])
    print(f"  {label}: {row}")
