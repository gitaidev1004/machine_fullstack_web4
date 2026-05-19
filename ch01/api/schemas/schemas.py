"""
api/schemas/schemas.py
1장 1.5절 (4)-⑤ API 배포 — Pydantic 입출력 스키마 정의

FastAPI의 자동 검증·직렬화에 사용됩니다.
"""
from pydantic import BaseModel, Field
from typing import List, Optional


# ──────────────────────────────────────────────
#  범용 단일 예측 스키마
# ──────────────────────────────────────────────
class FeatureInput(BaseModel):
    """
    범용 특성 입력 스키마.
    feature1, feature2를 받아 예측합니다.
    """
    feature1: float = Field(..., description="특성 1 (수치형)")
    feature2: float = Field(..., description="특성 2 (수치형)")

    class Config:
        json_schema_extra = {
            "example": {"feature1": 5.5, "feature2": 20.0}
        }


class PredictionOutput(BaseModel):
    """범용 예측 결과 스키마."""
    prediction: float
    message:    str


# ──────────────────────────────────────────────
#  학생 합격 예측 스키마
# ──────────────────────────────────────────────
class StudentInput(BaseModel):
    """학생 합격 예측 입력 스키마."""
    score:          float = Field(..., ge=0,  le=100, description="시험 점수 (0~100)")
    attendance:     float = Field(..., ge=0,  le=100, description="출석률 % (0~100)")
    extra_activity: int   = Field(..., ge=0,  le=10,  description="과외활동 수 (0~10)")

    class Config:
        json_schema_extra = {
            "example": {
                "score":          85.0,
                "attendance":     92.5,
                "extra_activity": 3,
            }
        }


class StudentOutput(BaseModel):
    """학생 합격 예측 결과 스키마."""
    passed:      int
    probability: float
    message:     str


# ──────────────────────────────────────────────
#  배치 예측 스키마
# ──────────────────────────────────────────────
class BatchStudentInput(BaseModel):
    """배치 예측 입력 스키마."""
    students: List[StudentInput] = Field(..., description="예측할 학생 목록")

    class Config:
        json_schema_extra = {
            "example": {
                "students": [
                    {"score": 85.0, "attendance": 92.5, "extra_activity": 3},
                    {"score": 42.0, "attendance": 60.0, "extra_activity": 0},
                ]
            }
        }


class BatchStudentOutput(BaseModel):
    """배치 예측 결과 스키마."""
    results:     List[StudentOutput]
    total:       int
    pass_count:  int
    pass_rate:   float


# ──────────────────────────────────────────────
#  서비스 상태 스키마
# ──────────────────────────────────────────────
class HealthResponse(BaseModel):
    """헬스체크 응답 스키마."""
    status:       str
    version:      str
    model_loaded: bool
    model_type:   Optional[str] = None
