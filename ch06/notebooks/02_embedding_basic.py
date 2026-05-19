"""
notebooks/02_embedding_basic.py
6.2절 실습 — Sentence Transformer 기본 임베딩 생성 및 유사도 계산
"""
from sentence_transformers import SentenceTransformer, util
import numpy as np

# ──────────────────────────────────────────────
#  모델 로드 (다국어 경량 모델 - 한국어 지원)
# ──────────────────────────────────────────────
# 최초 실행 시 HuggingFace Hub에서 자동 다운로드 (~90MB)
model = SentenceTransformer("paraphrase-multilingual-MiniLM-L12-v2")
print(f"모델 로드 완료 | 임베딩 차원: {model.get_sentence_embedding_dimension()}")

# ──────────────────────────────────────────────
#  단일 문장 임베딩
# ──────────────────────────────────────────────
sentence = "인공지능 기반 추천 시스템을 구축합니다"
embedding = model.encode(sentence)

print(f"\n[단일 문장 임베딩]")
print(f"  문장:      {sentence}")
print(f"  벡터 차원: {embedding.shape}")       # (384,)
print(f"  데이터 타입: {embedding.dtype}")      # float32
print(f"  처음 5개 값: {embedding[:5].round(4)}")

# ──────────────────────────────────────────────
#  복수 문장 배치 임베딩
# ──────────────────────────────────────────────
sentences = [
    "강아지가 공원에서 뛰어놀고 있다",
    "개가 공원에서 달리고 있다",
    "자동차가 고속도로를 달린다",
    "노트북으로 파이썬 코딩을 한다",
    "인공지능 머신러닝 모델을 학습한다",
    "딥러닝으로 이미지를 분류한다",
]

print(f"\n[배치 임베딩]")
embeddings = model.encode(
    sentences,
    batch_size=32,
    show_progress_bar=True,
)
print(f"  배치 임베딩 형태: {embeddings.shape}")  # (6, 384)

# ──────────────────────────────────────────────
#  코사인 유사도 계산
# ──────────────────────────────────────────────
query = "강아지가 공원에서 뛰어놀고 있다"
query_emb = model.encode(query, convert_to_tensor=True)

corpus = [
    "개가 공원에서 달리고 있다",       # 매우 유사
    "강아지와 고양이가 함께 있다",      # 유사
    "자동차가 고속도로를 달린다",       # 비유사
    "오늘 날씨가 매우 좋다",           # 비유사
    "반려동물과 산책을 즐긴다",        # 중간
]
corpus_emb = model.encode(corpus, convert_to_tensor=True)

scores = util.cos_sim(query_emb, corpus_emb)[0]

results = sorted(
    zip(corpus, scores.tolist()),
    key=lambda x: x[1],
    reverse=True,
)

print(f"\n[코사인 유사도 결과]")
print(f"쿼리: {query}")
print("-" * 60)
for sent, score in results:
    bar = "█" * int(score * 20)
    print(f"  [{score:.4f}] {bar:<20} {sent}")
