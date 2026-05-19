"""
notebooks/04_pytorch_basic.py
1장 1.3절 (3)-① PyTorch — 딥러닝 기초 실습

실행: python notebooks/04_pytorch_basic.py
"""
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np

print("=" * 55)
print("  PyTorch 기초 실습")
print(f"  버전: {torch.__version__}")
print(f"  GPU(CUDA) 사용 가능: {torch.cuda.is_available()}")
print("=" * 55)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"  사용 디바이스: {device}")

# ──────────────────────────────────────────────
#  1. 텐서(Tensor) 기초
# ──────────────────────────────────────────────
print("\n[1] 텐서 생성 및 기본 연산")

# 다양한 방법으로 텐서 생성
t1 = torch.tensor([1.0, 2.0, 3.0])
t2 = torch.zeros(3, 4)
t3 = torch.ones(2, 3)
t4 = torch.rand(3, 4)           # 균등분포 난수 [0, 1)
t5 = torch.randn(3, 4)          # 정규분포 난수

print(f"  1D 텐서: {t1}")
print(f"  zeros(3,4):\n{t2}")
print(f"\n  rand(3,4):\n{t4.round(decimals=3)}")

# 텐서 속성
print(f"\n  형태: {t4.shape}")
print(f"  타입: {t4.dtype}")
print(f"  디바이스: {t4.device}")

# NumPy 변환
arr = np.array([1.0, 2.0, 3.0])
t_from_np = torch.from_numpy(arr)
np_from_t  = t1.numpy()
print(f"\n  NumPy → Tensor: {t_from_np}")
print(f"  Tensor → NumPy: {np_from_t}")

# ──────────────────────────────────────────────
#  2. 텐서 연산
# ──────────────────────────────────────────────
print("\n[2] 텐서 연산")
a = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
b = torch.tensor([[5.0, 6.0], [7.0, 8.0]])

print(f"  a + b:\n{a + b}")
print(f"\n  a @ b (행렬 곱):\n{a @ b}")
print(f"\n  a.T (전치):\n{a.T}")
print(f"\n  a.sum()={a.sum():.1f}, a.mean()={a.mean():.2f}")

# ──────────────────────────────────────────────
#  3. 간단한 신경망 정의
# ──────────────────────────────────────────────
print("\n[3] 간단한 신경망 정의 (nn.Module)")

class SimpleNet(nn.Module):
    """
    3층 완전 연결 신경망 (Fully Connected Network)
    입력 → 은닉층1 → ReLU → 은닉층2 → ReLU → 출력
    """
    def __init__(self, in_dim: int, hidden: int, out_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.ReLU(),
            nn.Dropout(p=0.3),          # 과적합 방지
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, out_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


# 모델 생성 (입력 10차원, 은닉 32, 출력 2)
model = SimpleNet(in_dim=10, hidden=32, out_dim=2).to(device)
print(f"  모델 구조:\n{model}")

# 파라미터 수 확인
total_params = sum(p.numel() for p in model.parameters())
trainable    = sum(p.numel() for p in model.parameters() if p.requires_grad)
print(f"\n  총 파라미터: {total_params:,}")
print(f"  학습 가능한 파라미터: {trainable:,}")

# ──────────────────────────────────────────────
#  4. 간단한 학습 루프
# ──────────────────────────────────────────────
print("\n[4] 간단한 학습 루프")

# 합성 이진 분류 데이터 생성
torch.manual_seed(42)
N = 200
X_data = torch.randn(N, 10).to(device)
y_data = (X_data[:, 0] + X_data[:, 1] > 0).long().to(device)

print(f"  학습 데이터: X={X_data.shape}, y={y_data.shape}")
print(f"  클래스 분포: 0={y_data.eq(0).sum()}, 1={y_data.eq(1).sum()}")

# 손실 함수 및 옵티마이저
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.01)

# 학습 루프
EPOCHS = 30
model.train()
print(f"\n  {EPOCHS}에포크 학습 시작...")
for epoch in range(1, EPOCHS + 1):
    optimizer.zero_grad()           # 기울기 초기화
    logits = model(X_data)          # 순전파
    loss   = criterion(logits, y_data)
    loss.backward()                 # 역전파
    optimizer.step()                # 파라미터 업데이트

    if epoch % 10 == 0:
        # 정확도 계산
        with torch.no_grad():
            preds = logits.argmax(dim=1)
            acc   = (preds == y_data).float().mean().item()
        print(f"  Epoch {epoch:3d} | Loss: {loss.item():.4f} | Acc: {acc:.4f}")

# ──────────────────────────────────────────────
#  5. 모델 저장 및 로드
# ──────────────────────────────────────────────
print("\n[5] 모델 저장 및 로드")
import os
os.makedirs("model/saved", exist_ok=True)

# 전체 모델 저장
torch.save(model.state_dict(), "model/saved/simple_net.pt")
print("  저장: model/saved/simple_net.pt (state_dict)")

# 로드
new_model = SimpleNet(in_dim=10, hidden=32, out_dim=2).to(device)
new_model.load_state_dict(torch.load("model/saved/simple_net.pt", map_location=device))
new_model.eval()

with torch.no_grad():
    sample = torch.randn(5, 10).to(device)
    output = new_model(sample)
    probs  = torch.softmax(output, dim=1)
    preds  = output.argmax(dim=1)
print(f"\n  새 데이터 예측 (5건):")
for i, (pred, prob) in enumerate(zip(preds.cpu(), probs.cpu())):
    print(f"    샘플 {i+1}: 클래스={pred.item()}, 확률=[{prob[0]:.3f}, {prob[1]:.3f}]")

print("\n✅ PyTorch 기초 실습 완료!")
