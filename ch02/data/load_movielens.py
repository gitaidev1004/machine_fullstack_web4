import pandas as pd
import numpy as np
import os

def load_movielens_100k(data_dir: str = 'data/raw/ml-100k') -> pd.DataFrame:
    """MovieLens 100K 데이터 로드 및 기본 전처리"""
    # 평점 데이터 로드
    rating_path = os.path.join(data_dir, 'u.data')
    ratings = pd.read_csv(
        rating_path,
        sep='\t',
        names=['user_id', 'item_id', 'rating', 'timestamp'],
        encoding='latin-1'
    )

    # 영화 메타데이터 로드
    item_path = os.path.join(data_dir, 'u.item')
    movies = pd.read_csv(
        item_path,
        sep='|',
        names=['item_id', 'title', 'release_date', 'video_date',
               'imdb_url'] + [f'genre_{i}' for i in range(19)],
        encoding='latin-1'
    )[['item_id', 'title']]

    # 병합
    df = ratings.merge(movies, on='item_id', how='left')
    df['timestamp'] = pd.to_datetime(df['timestamp'], unit='s')

    print(f'전체 평점 수    : {len(df):,}')
    print(f'고유 사용자 수  : {df.user_id.nunique():,}')
    print(f'고유 상품(영화) 수: {df.item_id.nunique():,}')
    print(f'평균 평점       : {df.rating.mean():.2f}')
    print(f'데이터 희소성   : {1 - len(df)/(df.user_id.nunique()*df.item_id.nunique()):.4f}')

    return df


def filter_by_interaction(df: pd.DataFrame,
                           min_user_interactions: int = 20,
                           min_item_interactions: int = 10) -> pd.DataFrame:
    """최소 상호작용 수 기준 필터링 (콜드 스타트 완화)"""
    before = len(df)
    # 사용자 필터링
    user_counts = df.groupby('user_id').size()
    valid_users = user_counts[user_counts >= min_user_interactions].index
    df = df[df.user_id.isin(valid_users)]
    # 상품 필터링
    item_counts = df.groupby('item_id').size()
    valid_items = item_counts[item_counts >= min_item_interactions].index
    df = df[df.item_id.isin(valid_items)]

    print(f'필터 후 평점 수: {len(df):,} (제거: {before - len(df):,})')
    return df.reset_index(drop=True)


if __name__ == '__main__':
    df = load_movielens_100k()
    df = filter_by_interaction(df)