import torch
import torch.nn as nn
from torch_geometric.nn.conv import MessagePassing
from torch_geometric.utils import add_self_loops, degree

class LightGCNConv(MessagePassing):
    """LightGCN 레이어 — 활성화 함수 없는 순수 이웃 집계"""
    def __init__(self):
        super().__init__(aggr='add')  # 합산 집계

    def forward(self, x, edge_index):
        # 정규화: D^{-1/2} * A * D^{-1/2}
        row, col = edge_index
        deg      = degree(col, x.size(0), dtype=x.dtype)
        deg_inv_sqrt = deg.pow(-0.5)
        deg_inv_sqrt[deg_inv_sqrt == float('inf')] = 0
        norm = deg_inv_sqrt[row] * deg_inv_sqrt[col]
        return self.propagate(edge_index, x=x, norm=norm)

    def message(self, x_j, norm):
        return norm.view(-1, 1) * x_j  # 정규화된 이웃 메시지


class LightGCN(nn.Module):
    """LightGCN 추천 모델"""
    def __init__(self, num_users: int, num_items: int,
                 emb_dim: int = 64, n_layers: int = 3):
        super().__init__()
        self.n_layers  = n_layers
        self.user_emb  = nn.Embedding(num_users, emb_dim)
        self.item_emb  = nn.Embedding(num_items, emb_dim)
        self.conv      = LightGCNConv()
        # Xavier 초기화
        nn.init.xavier_uniform_(self.user_emb.weight)
        nn.init.xavier_uniform_(self.item_emb.weight)

    def forward(self, edge_index):
        # 사용자·상품 임베딩을 하나의 행렬로 합치기
        x = torch.cat([self.user_emb.weight,
                        self.item_emb.weight], dim=0)
        embeddings = [x]
        # K개 레이어를 쌓아 K-홉 이웃 정보 집계
        for _ in range(self.n_layers):
            x = self.conv(x, edge_index)
            embeddings.append(x)
        # 모든 레이어 임베딩의 평균 → 최종 임베딩
        final_emb = torch.stack(embeddings, dim=1).mean(dim=1)
        users, items = final_emb.split(
            [self.user_emb.num_embeddings,
             self.item_emb.num_embeddings])
        return users, items

    def bpr_loss(self, users, pos_items, neg_items):
        """BPR 손실: 양성 아이템 > 음성 아이템 순서를 강제"""
        user_emb, item_emb = self.forward(
            self._edge_index  # 캐시된 엣지 인덱스
        )
        u  = user_emb[users]
        pi = item_emb[pos_items]
        ni = item_emb[neg_items]
        pos_score = (u * pi).sum(dim=-1)
        neg_score = (u * ni).sum(dim=-1)
        # -log(sigmoid(pos - neg)) 최소화
        loss = -torch.log(torch.sigmoid(pos_score - neg_score)).mean()
        return loss
ml-fullstack/
  ├── data/
  │   ├── raw/ml-100k/          # MovieLens 원본 데이터
  │   └── processed/            # 전처리된 CSV
  ├── notebooks/
  │   ├── 02_eda_movielens.py   # 데이터 탐색
  │   └── 02_node2vec_movie.py  # 임베딩 학습 실험
  ├── model/
  │   ├── node2vec_movie.py     # Node2Vec 학습 스크립트
  │   └── saved/
  │       └── movie_node2vec.bin
  ├── api/
  │   ├── main.py
  │   └── routers/
  │       └── movie_recommend.py
  ├── service/
  │   └── movie_service.py
  ├── db/
  │   ├── connection.py
  │   ├── schema_movie.sql
  │   └── load_movie_data.py
  ├── .env
  └── requirements.txt
# MovieLens 100K 다운로드
mkdir -p data/raw && cd data/raw
wget https://files.grouplens.org/datasets/movielens/ml-100k.zip
unzip ml-100k.zip
ls ml-100k/
# u.data   : 사용자-영화 평점 (user_id, item_id, rating, timestamp)
# u.item   : 영화 메타데이터 (title, genres)
# u.user   : 사용자 메타데이터 (age, gender, occupation)