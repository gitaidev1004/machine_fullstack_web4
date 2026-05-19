"""
api/routers/predict.py
1장 1.5절 (4)-⑤ API 배포 — 예측 라우터

학습된 모델을 로드하고 REST API로 서빙합니다.
"""
import os
import numpy as np
import joblib
from fastapi import APIRouter, HTTPException
from api.schemas.schemas import (
    FeatureInput, PredictionOutput,
    StudentInput, StudentOutput,
    BatchStudentInput, BatchStudentOutput,
)

router = APIRouter(tags=["예측"])

# ── 모델 경로 설정
STUDENT_MODEL_PATH = "model/saved/student_pipe.joblib"
GENERAL_MODEL_PATH = "model/saved/logistic_pipe.joblib"

# ── 모델 로드 (모듈 임포트 시 로드)
_student_model = None
_general_model = None


def get_student_model():
    global _student_model
    if _student_model is None:
        if not os.path.exists(STUDENT_MODEL_PATH):
            raise FileNotFoundError(
                f"학생 모델 파일이 없습니다: {STUDENT_MODEL_PATH}\n"
                "notebooks/09_model_flow.py 또는 model/save_example.py를 먼저 실행하세요."
            )
        _student_model = joblib.load(STUDENT_MODEL_PATH)
    return _student_model


def get_general_model():
    global _general_model
    if _general_model is None:
        if not os.path.exists(GENERAL_MODEL_PATH):
            raise FileNotFoundError(
                f"일반 모델 파일이 없습니다: {GENERAL_MODEL_PATH}\n"
                "notebooks/03_sklearn_basic.py를 먼저 실행하세요."
            )
        _general_model = joblib.load(GENERAL_MODEL_PATH)
    return _general_model


# ──────────────────────────────────────────────
#  헬스체크
# ──────────────────────────────────────────────
@router.get("/health", summary="서비스 상태 확인")
async def health_check():
    """API 서버와 모델의 상태를 반환합니다."""
    student_loaded = os.path.exists(STUDENT_MODEL_PATH)
    general_loaded = os.path.exists(GENERAL_MODEL_PATH)
    return {
        "status":          "ok",
        "version":         "1.0.0",
        "student_model":   student_loaded,
        "general_model":   general_loaded,
        "student_path":    STUDENT_MODEL_PATH,
        "general_path":    GENERAL_MODEL_PATH,
    }


# ──────────────────────────────────────────────
#  범용 예측 엔드포인트
# ──────────────────────────────────────────────
@router.post(
    "/predict",
    response_model=PredictionOutput,
    summary="범용 단일 예측",
    description="feature1, feature2를 입력받아 예측값을 반환합니다.",
)
async def predict(data: FeatureInput):
    """범용 2특성 예측 — 두 값의 선형 결합 시뮬레이션."""
    try:
        # 시뮬레이션: 학습된 모델 없이도 동작하는 예시
        # 실제 서비스에서는 get_general_model().predict(X)를 사용합니다.
        result = float(data.feature1 * 0.6 + data.feature2 * 0.4)
        return PredictionOutput(
            prediction=round(result, 4),
            message=f"예측값: {result:.4f}",
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# ──────────────────────────────────────────────
#  학생 합격 예측 엔드포인트
# ──────────────────────────────────────────────
@router.post(
    "/student/predict",
    response_model=StudentOutput,
    summary="학생 합격 예측",
    description=(
        "학생의 점수(score), 출석률(attendance), 과외활동 수(extra_activity)를 "
        "입력받아 합격 여부와 합격 확률을 반환합니다."
    ),
)
async def predict_student(data: StudentInput):
    """학생 합격 예측 — 학습된 LogisticRegression Pipeline 사용."""
    try:
        model = get_student_model()
        X     = np.array([[data.score, data.attendance, data.extra_activity]])
        pred  = int(model.predict(X)[0])
        prob  = float(model.predict_proba(X)[0][1])
        label = "합격" if pred == 1 else "불합격"

        return StudentOutput(
            passed=pred,
            probability=round(prob, 4),
            message=f"{label} (합격 확률: {prob * 100:.1f}%)",
        )
    except FileNotFoundError as e:
        raise HTTPException(status_code=503, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# ──────────────────────────────────────────────
#  배치 예측 엔드포인트
# ──────────────────────────────────────────────
@router.post(
    "/student/batch",
    response_model=BatchStudentOutput,
    summary="학생 합격 배치 예측",
    description="여러 학생의 데이터를 한 번에 예측합니다.",
)
async def predict_students_batch(data: BatchStudentInput):
    """다수 학생 합격 배치 예측."""
    try:
        model = get_student_model()
        results = []
        pass_count = 0

        for student in data.students:
            X    = np.array([[student.score, student.attendance, student.extra_activity]])
            pred = int(model.predict(X)[0])
            prob = float(model.predict_proba(X)[0][1])

            if pred == 1:
                pass_count += 1

            label = "합격" if pred == 1 else "불합격"
            results.append(StudentOutput(
                passed=pred,
                probability=round(prob, 4),
                message=f"{label} (합격 확률: {prob * 100:.1f}%)",
            ))

        total     = len(results)
        pass_rate = pass_count / total if total > 0 else 0.0

        return BatchStudentOutput(
            results=results,
            total=total,
            pass_count=pass_count,
            pass_rate=round(pass_rate, 4),
        )
    except FileNotFoundError as e:
        raise HTTPException(status_code=503, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
