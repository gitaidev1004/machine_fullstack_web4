# 5장 MLOps 기반 모델 관리 및 배포 시스템 - 소스 코드

## 📁 디렉토리 구조

```
chapter5_source/
├── db/
│   ├── connection.py            # PostgreSQL 연결 관리
│   ├── schema_mlops.sql         # DB 테이블 DDL
│   └── analysis_queries.sql     # 성능 분석 SQL 쿼리
│
├── mlops/
│   ├── experiments/
│   │   ├── train_v1.py          # MLflow 기본 실험 추적
│   │   ├── train_v1_autolog.py  # autolog 활용
│   │   ├── eda_housing.py       # California Housing EDA
│   │   └── feature_engineering.py  # 파생 특성 생성
│   │
│   ├── registry/
│   │   ├── promote_model.py     # 모델 버전 승격/관리
│   │   └── select_best_model.py # 최적 모델 자동 선택
│   │
│   └── pipelines/
│       ├── retrain.py           # 자동 재학습 파이프라인
│       ├── drift_detection.py   # 드리프트 감지
│       ├── sync_to_db.py        # MLflow → DB 동기화
│       ├── performance_report.py # 성능 리포트 생성
│       └── scheduler.py         # 자동화 스케줄러
│
├── service/
│   └── model_loader.py          # 싱글톤 모델 레지스트리
│
├── api/
│   ├── main.py                  # FastAPI 진입점
│   ├── schemas/
│   │   └── mlops_schema.py      # Pydantic 스키마
│   └── routers/
│       └── mlops_predict.py     # 예측 API 라우터
│
├── .github/
│   └── workflows/
│       └── mlops_ci.yml         # GitHub Actions CI/CD
│
├── .env.example                 # 환경 변수 템플릿
└── requirements.txt             # 의존 패키지 목록
```

## 🚀 실행 순서

### 1. 환경 설정
```bash
# 가상환경 생성 및 활성화
python -m venv .venv
source .venv/bin/activate        # macOS/Linux
.venv\Scripts\activate           # Windows

# 패키지 설치
pip install -r requirements.txt

# 환경 변수 파일 복사 및 수정
cp .env.example .env
```

### 2. PostgreSQL 실행
```bash
docker run -d --name ml-postgres \
  -e POSTGRES_DB=mldb \
  -e POSTGRES_USER=mluser \
  -e POSTGRES_PASSWORD=mlpassword \
  -p 5432:5432 \
  postgres:16-alpine

# 스키마 초기화
psql -h localhost -U mluser -d mldb -f db/schema_mlops.sql
```

### 3. MLflow 서버 실행
```bash
mlflow server \
  --backend-store-uri postgresql://mluser:mlpassword@localhost:5432/mldb \
  --default-artifact-root ./mlruns \
  --host 0.0.0.0 --port 5000

# UI 확인: http://localhost:5000
```

### 4. 초기 모델 학습 및 레지스트리 등록
```bash
python mlops/experiments/train_v1.py
python mlops/registry/promote_model.py
```

### 5. FastAPI 서비스 실행
```bash
uvicorn api.main:app --reload --host 0.0.0.0 --port 8000

# Swagger UI: http://localhost:8000/docs
```

### 6. API 테스트
```bash
# 버전 목록 조회
curl http://localhost:8000/mlops/versions

# 예측 요청
curl -X POST http://localhost:8000/mlops/predict \
  -H 'Content-Type: application/json' \
  -d '{
    "MedInc": 8.3252, "HouseAge": 41.0,
    "AveRooms": 6.984, "AveBedrms": 1.024,
    "Population": 322.0, "AveOccup": 2.555,
    "Latitude": 37.88, "Longitude": -122.23,
    "model_version": "Production"
  }'

# 서비스 상태 확인
curl http://localhost:8000/mlops/health

# 모델 재로드 (무중단)
curl -X POST http://localhost:8000/mlops/reload
```

## 📋 교재 참조

이 소스 코드는 **AI 머신러닝 풀 스택 웹 서비스 개발** 교재의
**5장 MLOps 기반 모델 관리 및 배포 시스템**에 해당합니다.
