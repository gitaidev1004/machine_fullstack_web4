import pandas as pd
import psycopg2.extras
import numpy as np
from gensim.models import KeyedVectors
from db.connection import get_db_connection

def load_interactions_to_db(df: pd.DataFrame,
                             batch_size: int = 1000) -> None:
    """사용자-상품 상호작용 데이터를 DB에 배치 삽입"""
    records = [
        (int(row.user_id), int(row.item_id),
         float(row.rating) if pd.notna(row.rating) else None,
         'rate')
        for row in df.itertuples(index=False)
    ]
    sql = '''
        INSERT INTO interactions (user_id, item_id, rating, action_type)
        VALUES %s
        ON CONFLICT (user_id, item_id, action_type) DO UPDATE
            SET rating = EXCLUDED.rating
    '''
    with get_db_connection() as conn:
        cur = conn.cursor()
        psycopg2.extras.execute_values(
            cur, sql, records, page_size=batch_size)
        conn.commit()
    print(f'상호작용 {len(records):,}건 저장 완료')


def load_embeddings_to_db(wv: KeyedVectors,
                           model_ver: str = '1.0') -> None:
    """Node2Vec 임베딩 벡터를 DB에 저장"""
    records = []
    for node_id in wv.index_to_key:
        node_type = 'user' if node_id.startswith('u_') else 'item'
        embedding  = wv[node_id].tolist()
        records.append((node_id, node_type, model_ver, embedding))

    sql = '''
        INSERT INTO node_embeddings (node_id, node_type, model_ver, embedding)
        VALUES %s
        ON CONFLICT (node_id, model_ver) DO UPDATE
            SET embedding = EXCLUDED.embedding
    '''
    with get_db_connection() as conn:
        cur = conn.cursor()
        psycopg2.extras.execute_values(cur, sql, records)
        conn.commit()
    print(f'임베딩 {len(records)}개 저장 완료')