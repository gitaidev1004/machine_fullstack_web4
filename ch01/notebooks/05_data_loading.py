"""
notebooks/05_data_loading.py
1장 1.4절 (1) 데이터 구조 이해 — 다양한 데이터 포맷 로드

실행: python notebooks/05_data_loading.py
(data/generate_sample.py를 먼저 실행하세요)
"""
import pandas as pd
import json
import os

print("=" * 55)
print("  다양한 데이터 포맷 로드 실습")
print("=" * 55)

# 샘플 데이터 파일이 없으면 생성
if not os.path.exists("data/raw/customers.csv"):
    print("  샘플 데이터 생성 중...")
    os.system("python data/generate_sample.py")

# ──────────────────────────────────────────────
#  1. CSV 파일 로드
# ──────────────────────────────────────────────
print("\n[1] CSV 파일 로드")

df_csv = pd.read_csv(
    "data/raw/customers.csv",
    encoding="utf-8-sig",
)
print(f"  파일: data/raw/customers.csv")
print(f"  크기: {df_csv.shape}")
print(f"  컬럼: {df_csv.columns.tolist()}")
print(f"  타입:\n{df_csv.dtypes}")
print(f"\n  처음 3행:\n{df_csv.head(3).to_string(index=False)}")

# ──────────────────────────────────────────────
#  2. JSON 파일 로드
# ──────────────────────────────────────────────
print("\n[2] JSON 파일 로드")

# 간단한 JSON 생성 (없으면)
json_path = "data/raw/events.json"
if not os.path.exists(json_path):
    sample_events = [
        {"event_id": 1, "user_id": 101, "action": "view",
         "item": {"id": 501, "name": "무선 이어폰"}, "timestamp": "2024-01-01T10:00:00"},
        {"event_id": 2, "user_id": 102, "action": "purchase",
         "item": {"id": 502, "name": "노트북"}, "timestamp": "2024-01-01T10:05:00"},
        {"event_id": 3, "user_id": 101, "action": "purchase",
         "item": {"id": 501, "name": "무선 이어폰"}, "timestamp": "2024-01-01T10:10:00"},
    ]
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(sample_events, f, ensure_ascii=False, indent=2)

with open(json_path, "r", encoding="utf-8") as f:
    events = json.load(f)

# 중첩 JSON 평탄화
df_json = pd.json_normalize(events)
print(f"  파일: {json_path}")
print(f"  크기: {df_json.shape}")
print(f"  컬럼: {df_json.columns.tolist()}")
print(f"\n  데이터:\n{df_json.to_string(index=False)}")

# ──────────────────────────────────────────────
#  3. 로그 파일 로드 (탭 구분)
# ──────────────────────────────────────────────
print("\n[3] 로그 파일 로드 (탭 구분)")

log_path = "data/raw/access.log"
if not os.path.exists(log_path):
    log_lines = [
        "2024-01-01T10:00:01\t101\tview\t501",
        "2024-01-01T10:00:15\t102\tclick\t503",
        "2024-01-01T10:00:32\t101\tpurchase\t501",
        "2024-01-01T10:01:00\t103\tview\t502",
        "2024-01-01T10:01:20\t102\tpurchase\t503",
    ]
    with open(log_path, "w", encoding="utf-8") as f:
        f.write("\n".join(log_lines))

df_log = pd.read_csv(
    log_path,
    sep="\t",
    names=["timestamp", "user_id", "action", "item_id"],
    parse_dates=["timestamp"],
)
print(f"  파일: {log_path}")
print(f"  크기: {df_log.shape}")
print(f"\n  데이터:\n{df_log.to_string(index=False)}")

# ──────────────────────────────────────────────
#  4. 데이터 형식별 요약 비교
# ──────────────────────────────────────────────
print("\n[4] 데이터 형식별 요약")

summary = {
    "형식":   ["CSV", "JSON", "로그(탭)"],
    "파일":   ["customers.csv", "events.json", "access.log"],
    "행 수":  [df_csv.shape[0], df_json.shape[0], df_log.shape[0]],
    "열 수":  [df_csv.shape[1], df_json.shape[1], df_log.shape[1]],
    "로드 함수": ["pd.read_csv()", "pd.json_normalize()", "pd.read_csv(sep='\\t')"],
}
df_summary = pd.DataFrame(summary)
print(df_summary.to_string(index=False))

print("\n✅ 데이터 포맷 로드 실습 완료!")
