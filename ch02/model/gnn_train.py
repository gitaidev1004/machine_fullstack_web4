import torch
import torch.nn.functional as F
from torch_geometric.utils import negative_sampling
import joblib

# 학습 설정
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model  = model.to(device)
data   = data.to(device)
optimizer = torch.optim.Adam(model.parameters(), lr=0.01)

def train_epoch():
    model.train()
    optimizer.zero_grad()

    # 양성 엣지 (실제 상호작용)
    z = model.encode(data.x, data.edge_index)
    pos_pred = model.decode(z, data.edge_index)

    # 음성 엣지 (존재하지 않는 관계 샘플링)
    neg_edge_index = negative_sampling(
        edge_index=data.edge_index,
        num_nodes=data.num_nodes,
        num_neg_samples=data.num_edges
    )
    neg_pred = model.decode(z, neg_edge_index)

    # 이진 교차 엔트로피 손실
    pos_loss = F.binary_cross_entropy_with_logits(
        pos_pred, torch.ones_like(pos_pred))
    neg_loss = F.binary_cross_entropy_with_logits(
        neg_pred, torch.zeros_like(neg_pred))
    loss = pos_loss + neg_loss

    loss.backward()
    optimizer.step()
    return loss.item()

# 학습 루프
for epoch in range(1, 201):
    loss = train_epoch()
    if epoch % 20 == 0:
        print(f'Epoch {epoch:3d} | Loss: {loss:.4f}')

# 임베딩 추출 및 저장
model.eval()
with torch.no_grad():
    embeddings = model.encode(data.x, data.edge_index).cpu().numpy()

torch.save(model.state_dict(), 'model/saved/gcn_model.pt')
import numpy as np
np.save('model/saved/gcn_embeddings.npy', embeddings)
print(f'GCN 임베딩 shape: {embeddings.shape}')
print('GCN 모델 저장 완료')