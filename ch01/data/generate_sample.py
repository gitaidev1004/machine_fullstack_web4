"""
data/generate_sample.py
1장 실습용 샘플 데이터 생성 스크립트

실행: python data/generate_sample.py
"""
import os
import json
import numpy as np
import pandas as pd

os.makedirs("data/raw", exist_ok=True)
os.makedirs("data/processed", exist_ok=True)

rng = np.random.default_rng(seed=42)
print("=" * 50)
print("  실습용 샘플 데이터 생성")
print("=" * 50)

# ──────────────────────────────────────────────
#  1. 고객 데이터 (customers.csv)
# ──────────────────────────────────────────────
n = 100
cities    = ["서울", "부산", "대구", "인천", "광주", "대전", "울산"]
cats      = ["전자", "의류", "식품", "뷰티", "스포츠"]
genders   = ["M", "F"]
grades    = ["중학교", "고등학교", "대학교", "대학원"]

customers = {
    "customer_id":      range(1, n + 1),
    "name":             [f"고객{i:03d}" for i in range(1, n + 1)],
    "age":              rng.integers(18, 70, size=n).tolist(),
    "gender":           rng.choice(genders, size=n).tolist(),
    "city":             rng.choice(cities, size=n).tolist(),
    "education":        rng.choice(grades, size=n).tolist(),
    "purchase_amount":  (rng.uniform(10000, 600000, size=n)).astype(int).tolist(),
    "purchase_count":   rng.integers(1, 50, size=n).tolist(),
    "category":         rng.choice(cats, size=n).tolist(),
    "is_vip":           rng.choice([0, 1], size=n, p=[0.8, 0.2]).tolist(),
}

# 결측치 일부 추가 (현실적인 데이터)
df_cust = pd.DataFrame(customers)
miss_idx_age  = rng.choice(n, size=5, replace=False)
miss_idx_city = rng.choice(n, size=3, replace=False)
df_cust.loc[miss_idx_age,  "age"]  = np.nan
df_cust.loc[miss_idx_city, "city"] = np.nan

df_cust.to_csv("data/raw/customers.csv", index=False, encoding="utf-8-sig")
print(f"  고객 데이터 저장: data/raw/customers.csv  ({df_cust.shape})")

# ──────────────────────────────────────────────
#  2. 거래 데이터 (transactions.csv)
# ──────────────────────────────────────────────
n_tx = 300
transactions = {
    "transaction_id":  range(1, n_tx + 1),
    "customer_id":     rng.integers(1, n + 1, size=n_tx).tolist(),
    "item_id":         rng.integers(1001, 1051, size=n_tx).tolist(),
    "item_name":       rng.choice([f"상품{i:03d}" for i in range(1, 21)], size=n_tx).tolist(),
    "category":        rng.choice(cats, size=n_tx).tolist(),
    "amount":          (rng.uniform(5000, 200000, size=n_tx)).astype(int).tolist(),
    "quantity":        rng.integers(1, 5, size=n_tx).tolist(),
    "date":            pd.date_range("2024-01-01", periods=n_tx, freq="2h").strftime("%Y-%m-%d").tolist(),
}
df_tx = pd.DataFrame(transactions)
df_tx.to_csv("data/raw/transactions.csv", index=False, encoding="utf-8-sig")
print(f"  거래 데이터 저장: data/raw/transactions.csv  ({df_tx.shape})")

# ──────────────────────────────────────────────
#  3. 이벤트 로그 (events.json)
# ──────────────────────────────────────────────
actions = ["view", "click", "add_to_cart", "purchase", "review"]
events  = [
    {
        "event_id":   i + 1,
        "user_id":    int(rng.integers(1, 51)),
        "action":     rng.choice(actions, p=[0.4, 0.25, 0.15, 0.12, 0.08]),
        "item":       {"id": int(rng.integers(1001, 1051)),
                       "name": f"상품{int(rng.integers(1, 21)):03d}"},
        "timestamp":  f"2024-01-{rng.integers(1, 32):02d}T{rng.integers(0, 24):02d}:{rng.integers(0, 60):02d}:00",
        "session_id": f"sess_{rng.integers(1000, 9999)}",
    }
    for i in range(50)
]
with open("data/raw/events.json", "w", encoding="utf-8") as f:
    json.dump(events, f, ensure_ascii=False, indent=2)
print(f"  이벤트 로그 저장: data/raw/events.json  ({len(events)}건)")

# ──────────────────────────────────────────────
#  4. 액세스 로그 (access.log)
# ──────────────────────────────────────────────
log_lines = []
base_ts   = pd.Timestamp("2024-01-01 09:00:00")
actions_log = ["view", "click", "purchase", "search", "logout"]

for i in range(80):
    ts  = (base_ts + pd.Timedelta(minutes=int(rng.integers(0, 1440)))).strftime("%Y-%m-%dT%H:%M:%S")
    uid = int(rng.integers(1, 101))
    act = rng.choice(actions_log)
    iid = int(rng.integers(1001, 1051))
    log_lines.append(f"{ts}\t{uid}\t{act}\t{iid}")

with open("data/raw/access.log", "w", encoding="utf-8") as f:
    f.write("\n".join(log_lines))
print(f"  액세스 로그 저장: data/raw/access.log  ({len(log_lines)}건)")

# ──────────────────────────────────────────────
#  5. 학생 성적 데이터 (student_data.csv) — 분류 실습용
# ──────────────────────────────────────────────
n_s = 200
scores     = rng.integers(30, 101, size=n_s)
attendance = rng.uniform(50, 100, size=n_s)
extra_act  = rng.integers(0, 6, size=n_s)

# 합격 여부: 점수·출석·활동이 높을수록 합격 확률↑
logit = -6 + 0.07 * scores + 0.04 * attendance + 0.3 * extra_act
prob  = 1 / (1 + np.exp(-logit))
passed = (rng.uniform(0, 1, size=n_s) < prob).astype(int)

df_student = pd.DataFrame({
    "score":          scores,
    "attendance":     attendance.round(1),
    "extra_activity": extra_act,
    "passed":         passed,
})
df_student.to_csv("data/raw/student_data.csv", index=False)
print(f"  학생 데이터 저장: data/raw/student_data.csv  ({df_student.shape})")
print(f"    합격 비율: {passed.mean():.2%}")

# ──────────────────────────────────────────────
#  요약
# ──────────────────────────────────────────────
print("\n" + "=" * 50)
print("  생성 완료 파일 목록:")
for f in sorted(os.listdir("data/raw")):
    path = f"data/raw/{f}"
    size = os.path.getsize(path) / 1024
    print(f"    {f:<30s}  {size:6.1f} KB")
print("=" * 50)
