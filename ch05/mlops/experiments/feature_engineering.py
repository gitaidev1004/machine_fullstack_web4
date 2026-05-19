"""
California Housing 특성 엔지니어링
파일: mlops/experiments/feature_engineering.py
"""

import pandas as pd
from sklearn.datasets import fetch_california_housing


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """기존 특성으로부터 파생 특성을 생성하여 모델 성능을 향상시킵니다."""
    df = df.copy()

    # 방 대비 침실 비율 (낮을수록 넓은 방 구성)
    df['bedroom_ratio'] = df['AveBedrms'] / df['AveRooms']

    # 가구당 방 수 (거주 밀도 지표)
    df['rooms_per_person'] = df['AveRooms'] / df['AveOccup']

    # 소득 × 방 수 (구매력 지수)
    df['income_rooms'] = df['MedInc'] * df['AveRooms']

    # 도심까지의 거리 근사 (LA 기준: 위도 34.05, 경도 -118.24)
    df['dist_to_la'] = (
        (df['Latitude']  - 34.05) ** 2 +
        (df['Longitude'] - (-118.24)) ** 2
    ) ** 0.5

    # 샌프란시스코까지의 거리 (위도 37.77, 경도 -122.42)
    df['dist_to_sf'] = (
        (df['Latitude']  - 37.77) ** 2 +
        (df['Longitude'] - (-122.42)) ** 2
    ) ** 0.5

    # 인구 밀도 (단위 면적당 인구, 거리 역수 활용)
    df['pop_density'] = df['Population'] / (df['AveOccup'] + 1e-6)

    print(f'특성 엔지니어링 완료: {df.shape[1]}개 컬럼')
    return df


if __name__ == '__main__':
    housing = fetch_california_housing(as_frame=True)
    df = housing.frame
    df_eng = engineer_features(df)
    new_cols = ['bedroom_ratio', 'rooms_per_person',
                'income_rooms', 'dist_to_la', 'dist_to_sf', 'pop_density']
    print('\n=== 파생 특성 샘플 ===')
    print(df_eng[new_cols].head())
    print(f'\n파생 특성 기초 통계:\n{df_eng[new_cols].describe().round(4)}')
