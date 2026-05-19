"""
MovieLens 영화 추천 — Node2Vec 전체 파이프라인
실행: python model/node2vec_movie.py
"""
import pandas as pd
import networkx as nx
from node2vec import Node2Vec
import psycopg2.extras
from db.connection import get_db_connection
import os

MODEL_VER = 'node2vec_v1'
EMBED_DIM  = 64
WALK_LEN   = 30
NUM_WALKS  = 80


def load_graph_from_db() -> nx.Graph:
    """DB에서 평점 데이터를 읽어 이분 그래프 구성"""
    with get_db_connection() as conn:
        df = pd.read_sql_query(
            'SELECT user_id, item_id, rating FROM ml_ratings', conn)

    G = nx.Graph()
    for _, row in df.iterrows():
        u = f"u_{int(row.user_id)}"
        m = f"m_{int(row.item_id)}"
        G.add_edge(u, m, weight=float(row.rating))

    print(f'그래프: 노드 {G.number_of_nodes()}, 엣지 {G.number_of_edges()}')
    return G


def train_and_save_embeddings(G: nx.Graph) -> None:
    """Node2Vec 학습 후 임베딩을 DB에 저장"""
    # 학습
    n2v = Node2Vec(G, dimensions=EMBED_DIM, walk_length=WALK_LEN,
                   num_walks=NUM_WALKS, p=1, q=1, workers=4, seed=42)
    model = n2v.fit(window=10, min_count=1, batch_words=4)

    # 임베딩 수집
    records = []
    for node_id in model.wv.index_to_key:
        node_type = 'user' if node_id.startswith('u_') else 'movie'
        emb = model.wv[node_id].tolist()
        records.append((node_id, node_type, emb))

    # DB 저장
    with get_db_connection() as conn:
        cur = conn.cursor()
        psycopg2.extras.execute_values(
            cur,
            '''INSERT INTO ml_embeddings (node_id, node_type, embedding)
               VALUES %s
               ON CONFLICT (node_id) DO UPDATE
               SET embedding = EXCLUDED.embedding''',
            records
        )
        conn.commit()

    # 로컬 파일도 저장
    os.makedirs('model/saved', exist_ok=True)
    model.wv.save_word2vec_format(
        'model/saved/movie_node2vec.bin', binary=True)
    print(f'임베딩 {len(records)}개 저장 완료 (DB + 파일)')


if __name__ == '__main__':
    G = load_graph_from_db()
    train_and_save_embeddings(G)
    print('Node2Vec 파이프라인 완료!')