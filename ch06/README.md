# 6장. 벡터 검색 기반 AI 추천 시스템

## 프로젝트 개요
pgvector + Sentence Transformer를 활용한 시맨틱 검색 및 AI 추천 시스템

## 디렉토리 구조
```
ch6_project/
├── data/
│   ├── raw/                  # 원본 데이터 (CSV)
│   └── processed/            # 임베딩 벡터 (.npy)
├── notebooks/
│   ├── 01_similarity_demo.py   # 유사도 계산 데모
│   ├── 02_embedding_basic.py   # 기본 임베딩 실습
│   └── 03_embedding_viz.py     # t-SNE 시각화
├── data/
│   └── create_sample_data.py   # 샘플 데이터 생성
├── service/
│   ├── text_preprocessor.py    # 텍스트 전처리
│   ├── embedding_pipeline.py   # 배치 임베딩 파이프라인
│   ├── vector_search_service.py# 벡터 검색 서비스
│   ├── hybrid_search.py        # 하이브리드 검색
│   ├── rag_service.py          # RAG 서비스
│   └── embedding_cache.py      # Redis 임베딩 캐시
├── db/
│   ├── connection.py           # DB 연결 관리
│   ├── vector_store.py         # 벡터 저장/검색
│   └── schema.sql              # 테이블 DDL
├── api/
│   ├── main.py                 # FastAPI 앱 진입점
│   ├── routers/
│   │   └── vector_search.py    # 검색 라우터
│   └── schemas/
│       └── vector_schema.py    # 요청/응답 스키마
├── .env                        # 환경 변수 (수정 필요)
├── requirements.txt            # 의존 패키지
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

### 2. PostgreSQL(pgvector) 실행
```bash
docker run -d \
  --name ml-pgvector \
  -e POSTGRES_DB=vectordb \
  -e POSTGRES_USER=mluser \
  -e POSTGRES_PASSWORD=mlpassword \
  -p 5432:5432 \
  pgvector/pgvector:pg16
```

### 3. DB 테이블 생성
```bash
docker exec -i ml-pgvector psql -U mluser -d vectordb < db/schema.sql
```

### 4. 샘플 데이터 생성 및 임베딩
```bash
python data/create_sample_data.py
python service/embedding_pipeline.py
```

### 5. FastAPI 서버 실행
```bash
uvicorn api.main:app --reload --host 0.0.0.0 --port 8000
```

### 6. API 테스트
- Swagger UI: http://localhost:8000/docs
- 뉴스 검색: POST http://localhost:8000/api/v1/search/news
- 상품 검색: POST http://localhost:8000/api/v1/search/products
- 상품 추천: POST http://localhost:8000/api/v1/search/recommend

## 주요 기술 스택
| 기술 | 버전 | 역할 |
|------|------|------|
| Python | 3.11+ | 개발 언어 |
| sentence-transformers | 2.6+ | 텍스트 임베딩 |
| PostgreSQL | 16 | 관계형 DB |
| pgvector | 0.7+ | 벡터 검색 확장 |
| FastAPI | 0.110+ | REST API 서버 |
| Redis | 7+ | 임베딩 캐시 |
