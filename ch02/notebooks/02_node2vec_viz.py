import numpy as np
import matplotlib.pyplot as plt
import matplotlib
from sklearn.manifold import TSNE
from gensim.models import KeyedVectors

matplotlib.rcParams['font.family'] = 'Malgun Gothic'  # 한글 폰트

# 저장된 모델 로드
wv = KeyedVectors.load_word2vec_format(
    'model/saved/node2vec.bin', binary=True)

# 모든 노드 임베딩 수집
nodes = wv.index_to_key
vectors = np.array([wv[n] for n in nodes])

# t-SNE로 2차원 축소 (시각화용)
tsne = TSNE(n_components=2, random_state=42, perplexity=5)
reduced = tsne.fit_transform(vectors)

# 시각화
plt.figure(figsize=(10, 8))
for i, node in enumerate(nodes):
    color = 'steelblue' if node.startswith('u_') else 'tomato'
    marker = 'o' if node.startswith('u_') else 's'
    plt.scatter(reduced[i, 0], reduced[i, 1],
                c=color, marker=marker, s=100, zorder=5)
    plt.annotate(node, (reduced[i, 0], reduced[i, 1]),
                 fontsize=9, ha='center', va='bottom')

# 범례
from matplotlib.lines import Line2D
legend = [
    Line2D([0],[0], marker='o', color='steelblue', label='사용자', lw=0),
    Line2D([0],[0], marker='s', color='tomato',    label='상품',   lw=0),
]
plt.legend(handles=legend, fontsize=11)
plt.title('Node2Vec 임베딩 시각화 (t-SNE)', fontsize=14)
plt.tight_layout()
plt.savefig('notebooks/node2vec_tsne.png', dpi=150)