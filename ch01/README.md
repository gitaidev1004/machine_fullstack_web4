# 1장. 머신러닝·AI 개발 기초 및 환경 구축

## 개요
AI 머신러닝 풀 스택 웹 서비스 개발 교재 1장의 모든 실습 소스 코드입니다.

## 디렉토리 구조
```
ch1_project/
├── notebooks/
│   ├── 00_hello_ml.py          # 환경 설정 확인 (Hello ML)
│   ├── 01_numpy_basic.py       # NumPy 기초 실습
│   ├── 02_pandas_basic.py      # Pandas 기초 실습
│   ├── 03_sklearn_basic.py     # scikit-learn 기초 실습
│   ├── 04_pytorch_basic.py     # PyTorch 기초 실습
│   ├── 05_data_loading.py      # 다양한 데이터 포맷 로드
│   ├── 06_pandas_ops.py        # Pandas 필터링·집계 실습
│   ├── 07_preprocessing.py     # 결측치 처리 및 스케일링
│   ├── 08_data_split.py        # 데이터 분할 (Train/Val/Test)
│   └── 09_model_flow.py        # ML 모델 전체 흐름 (End-to-End)
├── model/
│   ├── save_example.py         # 모델 저장/버전 관리 예시
│   └── saved/                  # 저장된 모델 파일 (자동 생성)
├── api/
│   ├── main.py                 # FastAPI 앱 진입점
│   ├── routers/
│   │   └── predict.py          # 예측 라우터
│   └── schemas/
│       └── schemas.py          # Pydantic 스키마
├── data/
│   └── generate_sample.py      # 실습용 샘플 데이터 생성
├── .env                        # 환경 변수 (DB 접속 정보)
├── requirements.txt            # 의존 패키지 목록
└── README.md
```

## 빠른 시작

### 1. 가상환경 생성 및 패키지 설치
```bash
python -m venv .venv
source .venv/bin/activate        # macOS/Linux
# .venv\Scripts\activate         # Windows

pip install -r requirements.txt
```

### 2. 환경 설정 확인
```bash
python notebooks/00_hello_ml.py
```

### 3. 실습 순서
```bash
python notebooks/01_numpy_basic.py      # NumPy 기초
python notebooks/02_pandas_basic.py    # Pandas 기초
python notebooks/03_sklearn_basic.py   # scikit-learn 기초
python notebooks/04_pytorch_basic.py   # PyTorch 기초
python data/generate_sample.py         # 샘플 데이터 생성
python notebooks/05_data_loading.py    # 데이터 로드
python notebooks/06_pandas_ops.py      # Pandas 처리
python notebooks/07_preprocessing.py   # 전처리
python notebooks/08_data_split.py      # 데이터 분할
python notebooks/09_model_flow.py      # 전체 모델 흐름
```

### 4. FastAPI 서버 실행
```bash
uvicorn api.main:app --reload --host 0.0.0.0 --port 8000
# Swagger UI: http://localhost:8000/docs
```

## 주요 기술 스택
| 기술 | 버전 | 역할 |
|------|------|------|
| Python | 3.11+ | 개발 언어 |
| NumPy | 1.26+ | 수치 배열 연산 |
| Pandas | 2.2+ | 데이터프레임 처리 |
| scikit-learn | 1.4+ | ML 알고리즘·파이프라인 |
| PyTorch | 2.1+ | 딥러닝 프레임워크 |
| FastAPI | 0.110+ | REST API 서버 |
