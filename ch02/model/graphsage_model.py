import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import SAGEConv
from torch_geometric.loader import NeighborLoader
from torch_geometric.data import Data

class GraphSAGERecommender(nn.Module):
    """GraphSAGE 기반 추천 모델 — 대규모 그래프용"""
    def __init__(self, in_channels: int,
                 hidden_channels: int, out_channels: int):
        super().__init__()
        # SAGEConv: 이웃 샘플링 + 집계
        self.sage1 = SAGEConv(in_channels,  hidden_channels)
        self.sage2 = SAGEConv(hidden_channels, out_channels)
        self.bn1   = nn.BatchNorm1d(hidden_channels)
        self.dropout = nn.Dropout(0.3)

    def forward(self, x, edge_index):
        # 1층: 1-홉 이웃 집계
        x = self.sage1(x, edge_index)
        x = self.bn1(x)
        x = F.relu(x)
        x = self.dropout(x)
        # 2층: 2-홉 이웃 집계
        x = self.sage2(x, edge_index)
        return x  # 최종 노드 임베딩

    def predict_link(self, z, edge_index):
        """두 노드 임베딩의 내적으로 링크 존재 확률 예측"""
        src = z[edge_index[0]]
        dst = z[edge_index[1]]
        return (src * dst).sum(dim=-1)


# ── 미니배치 학습 (NeighborLoader)
def train_graphsage(data: Data, epochs: int = 100):
    model = GraphSAGERecommender(
        in_channels=data.num_node_features,
        hidden_channels=64,
        out_channels=32
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=0.005)

    # NeighborLoader: 이웃 2-홉을 각각 10개씩 샘플링
    loader = NeighborLoader(
        data,
        num_neighbors=[10, 5],  # 1홉 10개, 2홉 5개
        batch_size=256,
        input_nodes=None,       # 전체 노드
        shuffle=True
    )

    model.train()
    for epoch in range(1, epochs + 1):
        total_loss = 0
        for batch in loader:
            optimizer.zero_grad()
            z = model(batch.x, batch.edge_index)
            # 양성/음성 링크 예측 손실
            from torch_geometric.utils import negative_sampling
            neg_edge = negative_sampling(
                batch.edge_index, num_nodes=batch.num_nodes,
                num_neg_samples=batch.num_edges
            )
            pos_pred = model.predict_link(z, batch.edge_index)
            neg_pred = model.predict_link(z, neg_edge)
            loss = (
                F.binary_cross_entropy_with_logits(pos_pred, torch.ones_like(pos_pred)) +
                F.binary_cross_entropy_with_logits(neg_pred, torch.zeros_like(neg_pred))
            )
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        if epoch % 10 == 0:
            print(f'Epoch {epoch} | Avg Loss: {total_loss/len(loader):.4f}')
    return model