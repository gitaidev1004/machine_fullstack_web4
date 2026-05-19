"""
notebooks/01_numpy_basic.py
1장 1.3절 (2)-① NumPy — 수치 연산 기초 실습

실행: python notebooks/01_numpy_basic.py
"""
import numpy as np

print("=" * 50)
print("  NumPy 기초 실습")
print("=" * 50)

# ──────────────────────────────────────────────
#  1. 배열 생성
# ──────────────────────────────────────────────
print("\n[1] 배열 생성")

# 1D 배열 (벡터)
arr = np.array([1, 2, 3, 4, 5])
print(f"  1D 배열:  {arr}")
print(f"  형태:     {arr.shape}")   # (5,)
print(f"  타입:     {arr.dtype}")   # int64

# 2D 배열 (행렬)
mat = np.array([[1, 2, 3],
                [4, 5, 6]])
print(f"\n  2D 행렬 형태: {mat.shape}")  # (2, 3)
print(mat)

# 특수 배열 생성
print(f"\n  zeros(2,3):\n{np.zeros((2, 3))}")
print(f"\n  ones(2,3):\n{np.ones((2, 3))}")
print(f"\n  eye(3) (단위행렬):\n{np.eye(3)}")
print(f"\n  arange(0, 10, 2): {np.arange(0, 10, 2)}")
print(f"  linspace(0, 1, 5): {np.linspace(0, 1, 5)}")

# ──────────────────────────────────────────────
#  2. 수치 연산
# ──────────────────────────────────────────────
print("\n[2] 수치 연산 (브로드캐스팅)")
a = np.array([[1, 2, 3], [4, 5, 6]])
print(f"  원본:\n{a}")
print(f"\n  a * 2:\n{a * 2}")
print(f"\n  a + 10:\n{a + 10}")
print(f"\n  a ** 2:\n{a ** 2}")

# 배열 간 연산
b = np.array([[10, 20, 30], [40, 50, 60]])
print(f"\n  a + b:\n{a + b}")
print(f"  a * b:\n{a * b}")

# ──────────────────────────────────────────────
#  3. 행렬 연산
# ──────────────────────────────────────────────
print("\n[3] 행렬 연산")
A = np.array([[1, 2], [3, 4]])
B = np.array([[5, 6], [7, 8]])

print(f"  행렬 곱 (A @ B):\n{A @ B}")
print(f"\n  전치 (A.T):\n{A.T}")
print(f"\n  역행렬 (np.linalg.inv(A)):\n{np.linalg.inv(A).round(4)}")
print(f"\n  행렬식 (np.linalg.det(A)): {np.linalg.det(A):.2f}")

# ──────────────────────────────────────────────
#  4. 통계 함수
# ──────────────────────────────────────────────
print("\n[4] 통계 함수")
data = np.array([4, 7, 13, 2, 1, 9, 6, 12, 8, 3])
print(f"  데이터: {data}")
print(f"  평균:   {data.mean():.2f}")
print(f"  표준편차: {data.std():.2f}")
print(f"  최솟값: {data.min()} | 최댓값: {data.max()}")
print(f"  중앙값: {np.median(data):.1f}")
print(f"  25% 백분위: {np.percentile(data, 25):.1f}")
print(f"  75% 백분위: {np.percentile(data, 75):.1f}")

# 축(axis) 기준 통계
mat2 = np.array([[1, 2, 3], [4, 5, 6], [7, 8, 9]])
print(f"\n  행렬:\n{mat2}")
print(f"  열 평균 (axis=0): {mat2.mean(axis=0)}")
print(f"  행 평균 (axis=1): {mat2.mean(axis=1)}")

# ──────────────────────────────────────────────
#  5. 인덱싱 및 슬라이싱
# ──────────────────────────────────────────────
print("\n[5] 인덱싱 및 슬라이싱")
x = np.arange(12).reshape(3, 4)
print(f"  배열:\n{x}")
print(f"\n  x[1, 2] (1행 2열): {x[1, 2]}")
print(f"  x[:, 1] (1번 열 전체): {x[:, 1]}")
print(f"  x[0, :] (0번 행 전체): {x[0, :]}")
print(f"  x[1:, 2:] (슬라이싱):\n{x[1:, 2:]}")

# Boolean 인덱싱
print(f"\n  x > 6 (Boolean 마스크):\n{x > 6}")
print(f"  x[x > 6]: {x[x > 6]}")

# ──────────────────────────────────────────────
#  6. 형태 변환
# ──────────────────────────────────────────────
print("\n[6] 형태 변환 (reshape)")
v = np.arange(1, 13)
print(f"  원본 (12,): {v}")
print(f"  reshape(3,4):\n{v.reshape(3, 4)}")
print(f"  reshape(2,6):\n{v.reshape(2, 6)}")
print(f"  flatten(): {v.reshape(3,4).flatten()}")

# ──────────────────────────────────────────────
#  7. 난수 생성 (ML 데이터 시뮬레이션)
# ──────────────────────────────────────────────
print("\n[7] 난수 생성")
rng = np.random.default_rng(seed=42)  # 재현 가능한 난수
normal = rng.normal(loc=0.0, scale=1.0, size=(5, 3))  # 정규분포
uniform = rng.uniform(0, 1, size=5)                   # 균등분포
integers = rng.integers(0, 10, size=5)                # 정수 난수

print(f"  정규분포 (5×3):\n{normal.round(3)}")
print(f"  균등분포 (0~1): {uniform.round(3)}")
print(f"  정수 난수 (0~9): {integers}")

print("\n✅ NumPy 기초 실습 완료!")
