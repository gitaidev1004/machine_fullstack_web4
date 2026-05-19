"""
California Housing 데이터셋 탐색적 분석 (EDA)
파일: mlops/experiments/eda_housing.py
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import fetch_california_housing

# 데이터 로드
housing = fetch_california_housing(as_frame=True)
df = housing.frame

print(f'데이터셋 크기 : {df.shape}')
print(f'컬럼 목록    : {df.columns.tolist()}')
print(f'\n기초 통계:\n{df.describe().round(2)}')
print(f'\n결측치:\n{df.isnull().sum()}')

# 특성 설명
feature_desc = {
    'MedInc':      '중간 소득 (만 달러 단위)',
    'HouseAge':    '주택 연령 (년)',
    'AveRooms':    '평균 방 수',
    'AveBedrms':   '평균 침실 수',
    'Population':  '블록 그룹 인구',
    'AveOccup':    '평균 거주자 수',
    'Latitude':    '위도',
    'Longitude':   '경도',
    'MedHouseVal': '중간 주택 가격 (타겟)',
}
print('\n=== 특성 설명 ===')
for col, desc in feature_desc.items():
    print(f'  {col:12s}: {desc}')

# 상관관계 분석
corr = df.corr()
target_corr = corr['MedHouseVal'].sort_values(ascending=False)
print(f'\n타겟 변수 상관관계:\n{target_corr}')

# 수치형 변수 히스토그램
df.hist(bins=30, figsize=(14, 10))
plt.suptitle('California Housing - 변수별 분포', fontsize=14)
plt.tight_layout()
plt.savefig('notebooks/housing_hist.png', dpi=150)
plt.show()

# 상관관계 히트맵
plt.figure(figsize=(10, 8))
sns.heatmap(corr, annot=True, fmt='.2f', cmap='RdBu_r', center=0)
plt.title('특성 간 상관관계')
plt.tight_layout()
plt.savefig('notebooks/housing_corr.png', dpi=150)
plt.show()

print('\nEDA 완료. 시각화 파일 저장: notebooks/')
