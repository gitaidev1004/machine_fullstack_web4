# 2장 그래프 기반 추천 시스템 (Graph ML)

> 교재 **AI 머신러닝 풀 스택 웹 서비스 개발** — 2장 실습 소스 코드

---

## 프로젝트 구조

```
ch2_graph_ml/
  ├── notebooks/                  # EDA 및 실험용 스크립트
  │   ├── 02_graph_basics.py      # 그래프 기초 (인접 행렬, 엣지 리스트)
  │   ├── 02_networkx_bipartite.py # 이분 그래프 구성
  │   ├── 02_networkx_analysis.py  # 중심성 지표, 공통 이웃 분석
  │   ├── 02_node2vec_viz.py       # Node2Vec 임베딩 시각화 (t-SNE)
  ├── model/                      # 모델 학습 스크립트
  │   ├── node2vec_train.py        # Node2Vec 학습
  │   ├── node2vec_movie.py        # MovieLens Node2Vec 전체 파이프라인
  │   ├── gnn_model.py             # GCN 모델 정의
  │   ├── gnn_train.py             # GCN 학습 (링크 예측)
  │   ├── graphsage_model.py       # GraphSAGE 모델
  │   ├── gat_model.py             # GAT 모델
  │   ├── lightgcn_model.py        # LightGCN 모델
  │   ├── evaluate_rec.py          # 추천 평가 지표 (Precision@K, NDCG@K)
  │   └── saved/                   # 학습된 모델 저장 경로
  ├── data/                        # 데이터 처리
  │   ├── load_movielens.py        # MovieLens 데이터 로드·필터링
  │   └── split_data.py            # 학습/테스트 분리
  ├── db/                          # 데이터베이스
  │   ├── connection.py            # DB 연결 관리 (contextmanager)
  │   ├── connection_pool.py       # DB 커넥션 풀
  │   ├── schema_graph.sql         # 그래프 추천 시스템 스키마
  │   ├── schema_movie.sql         # MovieLens 전용 스키마
  │   ├── load_graph_data.py       # 상호작용·임베딩 DB 적재
  │   └── load_movie_data.py       # MovieLens 전체 데이터 DB 적재
  ├── service/                     # 비즈니스 로직
  │   ├── graph_service.py         # 유사 사용자·추천 조회
  │   ├── movie_service.py         # 영화 추천 서비스
  │   ├── cache_service.py         # 추천 결과 캐싱
  │   ├── social_recommend.py      # SNS 친구 추천 (Jaccard, Adamic-Adar)
  │   ├── link_analysis.py         # PageRank, HITS 링크 분석
  │   ├── cold_start.py            # 콜드 스타트 대응 (인기 영화 fallback)
  │   └── retrain_scheduler.py     # 모델 재학습 스케줄러
  ├── api/                         # FastAPI 서비스
  │   ├── main.py                  # FastAPI 진입점
  │   ├── routers/
  │   │   ├── recommend.py         # 범용 추천 API
  │   │   └── movie_recommend.py   # 영화 추천 API
  │   └── schemas/
  │       └── recommend_schema.py  # 입출력 Pydantic 스키마
  ├── .env.example                 # 환경 변수 예시 (복사 후 .env로 사용)
  ├── .gitignore
  ├── requirements.txt
  └── README.md
```

---

## 빠른 시작

### 1. 가상환경 생성 및 라이브러리 설치

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate

pip install -r requirements.txt
```

### 2. 환경 변수 설정

```bash
cp .env.example .env
# .env 파일을 열어 DB 접속 정보 수정
```

### 3. PostgreSQL 실행 (Docker)

```bash
docker run -d \
  --name ml-postgres \
  -e POSTGRES_DB=mldb \
  -e POSTGRES_USER=mluser \
  -e POSTGRES_PASSWORD=mlpassword \
  -p 5432:5432 \
  postgres:16-alpine
```

### 4. DB 스키마 생성

```bash
psql -U mluser -d mldb -f db/schema_graph.sql
psql -U mluser -d mldb -f db/schema_movie.sql
```

### 5. MovieLens 데이터 다운로드 및 적재

```bash
mkdir -p data/raw && cd data/raw
wget https://files.grouplens.org/datasets/movielens/ml-100k.zip
unzip ml-100k.zip
cd ../..

python db/load_movie_data.py
```

### 6. Node2Vec 모델 학습

```bash
python model/node2vec_movie.py
# 약 3~5분 소요
```

### 7. FastAPI 서버 실행

```bash
uvicorn api.main:app --reload --host 0.0.0.0 --port 8000
```

### 8. API 테스트

```bash
# 사용자 1번에게 영화 5편 추천
curl http://localhost:8000/api/v1/movies/recommend/1?top_k=5

# Star Wars(item_id=50)와 유사한 영화 3편 검색
curl http://localhost:8000/api/v1/movies/similar/50?top_k=3

# Swagger UI 접속
open http://localhost:8000/docs
```

---

## 실습 순서 (교재 기준)

| 순서 | 파일 | 내용 |
|------|------|------|
| 1 | `notebooks/02_graph_basics.py` | 그래프 기초 개념 실습 |
| 2 | `notebooks/02_networkx_bipartite.py` | 이분 그래프 구성 |
| 3 | `notebooks/02_networkx_analysis.py` | 중심성 지표 분석 |
| 4 | `model/node2vec_train.py` | Node2Vec 기초 실습 |
| 5 | `notebooks/02_node2vec_viz.py` | 임베딩 t-SNE 시각화 |
| 6 | `model/gnn_model.py` + `gnn_train.py` | GCN 구현 및 학습 |
| 7 | `model/graphsage_model.py` | GraphSAGE 심화 |
| 8 | `model/gat_model.py` | GAT 심화 |
| 9 | `model/lightgcn_model.py` | LightGCN 심화 |
| 10 | `db/load_movie_data.py` → `model/node2vec_movie.py` | 통합 프로젝트 |
| 11 | `uvicorn api.main:app` | FastAPI 서비스 배포 |

---

## 참고 자료

- [NetworkX 공식 문서](https://networkx.org/documentation/stable/)
- [node2vec PyPI](https://pypi.org/project/node2vec/)
- [PyTorch Geometric](https://pytorch-geometric.readthedocs.io/)
- [MovieLens Dataset](https://grouplens.org/datasets/movielens/)
- [FastAPI 공식 문서](https://fastapi.tiangolo.com/)
