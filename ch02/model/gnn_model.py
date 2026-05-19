import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv, SAGEConv
from torch_geometric.data import Data
import numpy as np

# ─ 1. 그래프 데이터 구성 (PyG 형식)
# edge_index: [2, E] 형태의 텐서 (출발·도착 노드 인덱스)
# x: [N, F] 형태의 노드 특성 행렬

# 노드 인덱스: 0~3=사용자, 4~8=상품 (총 9개)
edge_index = torch.tensor([
    [0, 0, 1, 1, 2, 2, 3, 3],   # source
    [4, 5, 5, 6, 4, 7, 6, 8],   # target
], dtype=torch.long)

# 노드 특성 (사용자: 원핫 또는 임베딩, 상품: 카테고리 특성)
x = torch.eye(9, dtype=torch.float)  # 9×9 단위행렬 (간단한 초기 특성)

# 엣지 가중치 (평점)
edge_weight = torch.tensor([5.0, 3.0, 4.0, 5.0, 2.0, 4.0, 3.0, 5.0])

data = Data(x=x, edge_index=edge_index, edge_attr=edge_weight)
print(f'노드 수: {data.num_nodes}, 엣지 수: {data.num_edges}')

# ─ 2. GCN 모델 정의
class GCNRecommender(nn.Module):
    def __init__(self, in_channels, hidden_channels, out_channels):
        super().__init__()
        self.conv1 = GCNConv(in_channels, hidden_channels)
        self.conv2 = GCNConv(hidden_channels, out_channels)
        self.dropout = nn.Dropout(p=0.3)

    def encode(self, x, edge_index):
        """노드 임베딩 생성 (인코딩)"""
        x = self.conv1(x, edge_index)
        x = F.relu(x)
        x = self.dropout(x)
        x = self.conv2(x, edge_index)
        return x

    def decode(self, z, edge_index):
        """엣지 존재 확률 예측 (내적 기반)"""
        src = z[edge_index[0]]
        dst = z[edge_index[1]]
        return (src * dst).sum(dim=-1)

    def forward(self, x, edge_index):
        z = self.encode(x, edge_index)
        return self.decode(z, edge_index)

# ─ 3. 모델 생성
model = GCNRecommender(
    in_channels=9,      # 입력 특성 차원 (노드 수 = 단위행렬 크기)
    hidden_channels=32, # 은닉층 차원
    out_channels=16,    # 출력 임베딩 차원
)
print(model)