#!/bin/bash
# ============================================================
#  setup.sh — 6장 프로젝트 초기 설정 자동화 스크립트
#  사용법: bash setup.sh
# ============================================================

set -e  # 오류 발생 시 즉시 중단

echo "=============================================="
echo "  6장 벡터 검색 AI 추천 시스템 환경 설정"
echo "=============================================="

# ── 1. Python 버전 확인
echo ""
echo "[1/6] Python 버전 확인..."
python3 --version || { echo "Python3가 설치되지 않았습니다."; exit 1; }

# ── 2. 가상환경 생성
echo ""
echo "[2/6] 가상환경 생성..."
if [ ! -d ".venv" ]; then
    python3 -m venv .venv
    echo "  .venv 생성 완료"
else
    echo "  .venv 이미 존재함 (건너뜀)"
fi

# ── 3. 가상환경 활성화 및 패키지 설치
echo ""
echo "[3/6] 패키지 설치..."
source .venv/bin/activate
pip install --upgrade pip -q
pip install -r requirements.txt -q
echo "  패키지 설치 완료"

# ── 4. Docker 서비스 시작 (pgvector + Redis)
echo ""
echo "[4/6] Docker 서비스 시작 (pgvector + Redis)..."
if command -v docker &> /dev/null; then
    docker compose up -d
    echo "  Docker 서비스 시작 완료"
    echo "  DB 초기화 대기 중 (10초)..."
    sleep 10
else
    echo "  ⚠ Docker가 설치되지 않았습니다."
    echo "  수동으로 PostgreSQL(pgvector)와 Redis를 설정하세요."
fi

# ── 5. 샘플 데이터 생성 및 임베딩
echo ""
echo "[5/6] 샘플 데이터 생성 및 DB 적재..."
python3 data/create_sample_data.py
python3 service/embedding_pipeline.py
echo "  데이터 준비 완료"

# ── 6. FastAPI 서버 실행 안내
echo ""
echo "[6/6] 설정 완료!"
echo ""
echo "=============================================="
echo "  서버 실행 명령어:"
echo "  source .venv/bin/activate"
echo "  uvicorn api.main:app --reload --port 8000"
echo ""
echo "  Swagger UI: http://localhost:8000/docs"
echo "  API 테스트: python tests/test_api.py"
echo "=============================================="
