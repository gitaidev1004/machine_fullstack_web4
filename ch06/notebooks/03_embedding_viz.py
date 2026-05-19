"""
notebooks/03_embedding_viz.py
6.2절 실습 — 임베딩 t-SNE 시각화
"""
import os
import numpy as np
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE
from sentence_transformers import SentenceTransformer

# 한국어 폰트 설정 (pip install koreanize-matplotlib)
try:
    import koreanize_matplotlib  # noqa: F401
except ImportError:
    print("⚠ koreanize-matplotlib 미설치. 한글이 깨질 수 있습니다.")
    print("   pip install koreanize-matplotlib 로 설치하세요.")

os.makedirs("notebooks", exist_ok=True)

# ──────────────────────────────────────────────
#  다양한 카테고리의 문장 준비
# ──────────────────────────────────────────────
sentences_viz = [
    # 동물 (파란색)
    "강아지가 뛰어논다",
    "개가 짖고 있다",
    "고양이가 잠을 잔다",
    "고양이가 야옹한다",
    "강아지와 고양이가 함께 논다",
    # 기술 (빨간색)
    "파이썬 코딩을 한다",
    "자바스크립트 웹 개발",
    "머신러닝 모델 학습",
    "AI 추천 시스템 구축",
    "딥러닝 이미지 분류",
    # 음식 (초록색)
    "오늘 점심은 비빔밥",
    "저녁에 삼겹살 구워 먹기",
    "커피 한 잔 마신다",
    "디저트로 케이크",
    "떡볶이가 먹고 싶다",
]

categories = ["동물"] * 5 + ["기술"] * 5 + ["음식"] * 5
colors      = ["#2196F3"] * 5 + ["#F44336"] * 5 + ["#4CAF50"] * 5
markers     = ["o"] * 5 + ["s"] * 5 + ["^"] * 5

# 모델 로드 및 임베딩
model = SentenceTransformer("paraphrase-multilingual-MiniLM-L12-v2")
embs = model.encode(sentences_viz)
print(f"임베딩 형태: {embs.shape}")

# t-SNE로 2차원 축소
tsne = TSNE(
    n_components=2,
    random_state=42,
    perplexity=5,
    n_iter=1000,
    learning_rate="auto",
    init="random",
)
embs_2d = tsne.fit_transform(embs)
print(f"t-SNE 완료: {embs_2d.shape}")

# ──────────────────────────────────────────────
#  시각화
# ──────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(12, 8))

# 카테고리별 범례를 위한 핸들
legend_handles = {}
for i, (text, cat) in enumerate(zip(sentences_viz, categories)):
    sc = ax.scatter(
        embs_2d[i, 0], embs_2d[i, 1],
        c=colors[i],
        marker=markers[i],
        s=150,
        alpha=0.8,
        edgecolors="white",
        linewidth=0.5,
        label=cat if cat not in legend_handles else "_nolegend_",
        zorder=3,
    )
    if cat not in legend_handles:
        legend_handles[cat] = sc

    ax.annotate(
        text,
        (embs_2d[i, 0], embs_2d[i, 1]),
        textcoords="offset points",
        xytext=(8, 5),
        fontsize=9,
        color="#333333",
    )

ax.set_title("임베딩 t-SNE 시각화 (의미적 군집)", fontsize=14, pad=15)
ax.set_xlabel("t-SNE 차원 1")
ax.set_ylabel("t-SNE 차원 2")
ax.legend(title="카테고리", loc="best")
ax.grid(True, alpha=0.3, linestyle="--")

plt.tight_layout()
save_path = "notebooks/embedding_tsne.png"
plt.savefig(save_path, dpi=150, bbox_inches="tight")
print(f"시각화 저장 완료: {save_path}")
plt.show()
