import pandas as pd
import numpy as np

def temporal_split(df: pd.DataFrame,
                   test_ratio: float = 0.2) -> tuple:
    """시간 순서 기반 학습/테스트 분리 (데이터 누수 방지)"""
    df = df.sort_values('timestamp').reset_index(drop=True)
    split_idx = int(len(df) * (1 - test_ratio))
    train_df = df.iloc[:split_idx]
    test_df  = df.iloc[split_idx:]

    # 테스트에 학습에 없는 사용자/상품이 없도록 필터링
    test_df = test_df[
        test_df.user_id.isin(train_df.user_id) &
        test_df.item_id.isin(train_df.item_id)
    ]
    print(f'학습 데이터: {len(train_df):,}건')
    print(f'테스트 데이터: {len(test_df):,}건')
    return train_df, test_df


def leave_one_out_split(df: pd.DataFrame) -> tuple:
    """각 사용자의 가장 최근 상호작용 1개를 테스트로 분리"""
    df = df.sort_values(['user_id', 'timestamp'])
    # 각 사용자의 마지막 상호작용 인덱스 추출
    last_idx = df.groupby('user_id').tail(1).index
    test_df  = df.loc[last_idx]
    train_df = df.drop(last_idx)
    print(f'학습: {len(train_df):,}건, 테스트(유저당 1개): {len(test_df):,}건')
    return train_df, test_df


if __name__ == '__main__':
    from data.load_movielens import load_movielens_100k, filter_by_interaction
    df = load_movielens_100k()
    df = filter_by_interaction(df)
    train_df, test_df = leave_one_out_split(df)