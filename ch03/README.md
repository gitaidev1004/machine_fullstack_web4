# 3장. 고객 세분화 및 마케팅 자동화 시스템

AI 머신러닝 풀스택 웹 서비스 개발 — 3장 실습 프로젝트

## 프로젝트 구조

```
chapter3_project/
├── data/
│   ├── raw/                # 원본 데이터 (online_retail.xlsx 저장 위치)
│   └── processed/          # 전처리된 데이터 (자동 생성)
├── notebooks/              # EDA 및 실험용 Python 스크립트
│   ├── 02_kmeans_optimal_k.py
│   ├── 03_hierarchical_clustering.py
│   ├── 04_cluster_visualization.py
│   ├── 05_online_retail_eda.py
│   ├── 06_preprocessing.py
│   ├── 07_rfm_features.py
│   └── 08_vip_analysis.py
├── model/
│   ├── clustering/
│   │   └── kmeans_model.py     # K-Means 학습 스크립트
│   └── saved/                  # 학습된 모델 파일 (자동 생성)
├── api/
│   ├── main.py                 # FastAPI 진입점
│   ├── routers/
│   │   └── customer_router.py  # 고객 세분화 라우터
│   └── schemas/
│       └── customer_schema.py  # Pydantic 스키마
├── service/
│   ├── ml_segmentation_service.py  # ML 예측 서비스
│   ├── segmentation_service.py     # DB 저장 서비스
│   └── marketing_automation.py     # 마케팅 자동화
├── db/
│   ├── connection.py           # DB 연결 관리
│   ├── segmentation_schema.sql # 테이블 DDL
│   └── segment_queries.py      # 조회 쿼리 함수
├── .env                        # 환경 변수 (DB 접속 정보)
├── requirements.txt            # 의존 패키지 목록
└── README.md
```

## 빠른 시작

### 1. 가상환경 생성 및 패키지 설치

```bash
python -m venv .venv

# Windows
.venv\Scripts\activate

# macOS/Linux
source .venv/bin/activate

pip install -r requirements.txt
```

### 2. 데이터 준비

UCI Online Retail 데이터셋을 다운로드하여 `data/raw/online_retail.xlsx`에 저장합니다.

- 다운로드: https://archive.ics.uci.edu/ml/datasets/Online+Retail

또는 샘플 데이터 생성 스크립트를 실행합니다:

```bash
python notebooks/generate_sample_data.py
```

### 3. 데이터 전처리 및 모델 학습

```bash
# EDA
python notebooks/05_online_retail_eda.py

# 전처리
python notebooks/06_preprocessing.py

# RFM 특성 추출
python notebooks/07_rfm_features.py

# 최적 K 탐색
python notebooks/02_kmeans_optimal_k.py

# K-Means 모델 학습
python model/clustering/kmeans_model.py

# 군집 시각화
python notebooks/04_cluster_visualization.py
```

### 4. PostgreSQL 설정

```bash
# Docker로 PostgreSQL 실행
docker run -d \
  --name ml-postgres \
  -e POSTGRES_DB=mldb \
  -e POSTGRES_USER=mluser \
  -e POSTGRES_PASSWORD=mlpassword \
  -p 5432:5432 \
  postgres:16-alpine

# 스키마 생성
psql -U mluser -d mldb -f db/segmentation_schema.sql
```

### 5. FastAPI 서비스 실행

```bash
uvicorn api.main:app --reload --port 8000
```

- Swagger UI: http://localhost:8000/docs
- Health Check: http://localhost:8000/health

## API 테스트

```bash
# RFM 기반 세그먼트 예측
curl -X POST http://localhost:8000/customer/predict \
  -H 'Content-Type: application/json' \
  -d '{"recency": 5, "frequency": 45, "monetary": 12500}'

# 세그먼트 요약 조회
curl http://localhost:8000/customer/segments/summary
```

## 실습 순서

1. `notebooks/05_online_retail_eda.py` — 데이터 탐색
2. `notebooks/06_preprocessing.py` — 전처리
3. `notebooks/07_rfm_features.py` — RFM 추출
4. `notebooks/02_kmeans_optimal_k.py` — 최적 K 탐색
5. `notebooks/03_hierarchical_clustering.py` — 계층적 군집화
6. `model/clustering/kmeans_model.py` — 모델 학습 및 저장
7. `notebooks/04_cluster_visualization.py` — 결과 시각화
8. `notebooks/08_vip_analysis.py` — VIP 고객 분석
9. `uvicorn api.main:app --reload` — API 서비스 실행
