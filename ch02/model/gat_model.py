import torch
import torch.nn.functional as F
from torch_geometric.nn import GATConv

class GATRecommender(torch.nn.Module):
    """GAT(Graph Attention Network) 기반 추천 모델"""
    def __init__(self, in_channels: int,
                 hidden_channels: int, out_channels: int,
                 heads: int = 4):
        super().__init__()
        # 멀티-헤드 어텐션: heads개의 독립적 어텐션을 병렬 계산
        self.gat1 = GATConv(in_channels,  hidden_channels,
                            heads=heads, dropout=0.3,
                            concat=True)   # 헤드 출력 이어붙이기
        self.gat2 = GATConv(hidden_channels * heads,
                            out_channels,
                            heads=1,
                            concat=False,  # 단일 헤드, 평균
                            dropout=0.3)

    def forward(self, x, edge_index):
        x = F.dropout(x, p=0.3, training=self.training)
        x = self.gat1(x, edge_index)
        x = F.elu(x)           # ELU 활성화 (음수 입력에도 기울기 보존)
        x = F.dropout(x, p=0.3, training=self.training)
        x = self.gat2(x, edge_index)
        return x

    def get_attention_weights(self, x, edge_index):
        """어텐션 가중치 반환 — 어떤 이웃이 중요했는지 해석에 활용"""
        _, (edge_idx, alpha) = self.gat1(
            x, edge_index, return_attention_weights=True)
        return edge_idx, alpha  # alpha: [E, heads]


# 어텐션 가중치 시각화
def visualize_attention(model, data):
    import matplotlib.pyplot as plt
    import numpy as np
    model.eval()
    with torch.no_grad():
        edge_idx, alpha = model.get_attention_weights(
            data.x, data.edge_index)
    # 헤드별 평균 어텐션
    avg_alpha = alpha.mean(dim=1).cpu().numpy()
    # 상위 10개 중요 엣지 출력
    top_edges = np.argsort(avg_alpha)[::-1][:10]
    print('가장 어텐션 가중치가 높은 엣지 (중요 관계):')
    for idx in top_edges:
        src = data.edge_index[0, idx].item()
        dst = data.edge_index[1, idx].item()
        print(f'  노드 {src:3d} → 노드 {dst:3d}: {avg_alpha[idx]:.4f}')