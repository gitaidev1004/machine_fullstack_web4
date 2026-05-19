#!/bin/bash
# ============================================================
#  setup.sh — 1장 프로젝트 초기 설정 자동화 스크립트
#  사용법: bash setup.sh
# ============================================================

set -e   # 오류 발생 시 즉시 중단

echo "=============================================="
echo "  1장 머신러닝·AI 개발 기초 환경 설정"
echo "=============================================="

# ── 1. Python 버전 확인
echo ""
echo "[1/5] Python 버전 확인..."
python3 --version || { echo "Python3가 설치되지 않았습니다."; exit 1; }

# ── 2. 가상환경 생성
echo ""
echo "[2/5] 가상환경 생성..."
if [ ! -d ".venv" ]; then
    python3 -m venv .venv
    echo "  .venv 생성 완료"
else
    echo "  .venv 이미 존재함 (건너뜀)"
fi

# ── 3. 패키지 설치
echo ""
echo "[3/5] 패키지 설치..."
source .venv/bin/activate
pip install --upgrade pip -q
pip install -r requirements.txt -q
echo "  패키지 설치 완료"

# ── 4. 샘플 데이터 생성
echo ""
echo "[4/5] 샘플 데이터 생성..."
python3 data/generate_sample.py
echo "  샘플 데이터 생성 완료"

# ── 5. 환경 확인 테스트
echo ""
echo "[5/5] 환경 확인 테스트..."
python3 notebooks/00_hello_ml.py

echo ""
echo "=============================================="
echo "  설정 완료! 다음 순서로 실습을 진행하세요:"
echo ""
echo "  source .venv/bin/activate"
echo ""
echo "  # 1. 기초 실습"
echo "  python notebooks/01_numpy_basic.py"
echo "  python notebooks/02_pandas_basic.py"
echo "  python notebooks/03_sklearn_basic.py"
echo "  python notebooks/04_pytorch_basic.py"
echo ""
echo "  # 2. 데이터 처리"
echo "  python notebooks/05_data_loading.py"
echo "  python notebooks/06_pandas_ops.py"
echo "  python notebooks/07_preprocessing.py"
echo "  python notebooks/08_data_split.py"
echo ""
echo "  # 3. 전체 모델 흐름"
echo "  python notebooks/09_model_flow.py"
echo ""
echo "  # 4. 학생 합격 예측 모델 학습"
echo "  python train_student.py"
echo ""
echo "  # 5. FastAPI 서버 실행"
echo "  uvicorn api.main:app --reload --port 8000"
echo "  # → http://localhost:8000/docs"
echo "=============================================="
