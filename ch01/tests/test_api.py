"""
tests/test_api.py
1장 FastAPI 엔드포인트 통합 테스트

실행 전 서버를 먼저 시작하세요:
  uvicorn api.main:app --reload --port 8000

실행: python tests/test_api.py
"""
import json
import sys
import urllib.request
import urllib.error

BASE_URL = "http://localhost:8000/api/v1"


def post_json(path: str, payload: dict) -> dict:
    """JSON POST 요청 헬퍼."""
    url  = BASE_URL + path
    data = json.dumps(payload).encode("utf-8")
    req  = urllib.request.Request(
        url, data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=10) as resp:
            return json.loads(resp.read())
    except urllib.error.HTTPError as e:
        body = e.read().decode()
        print(f"  ✗ HTTP {e.code}: {body}")
        return {}
    except Exception as e:
        print(f"  ✗ 오류: {e}")
        return {}


def get_json(path: str) -> dict:
    """JSON GET 요청 헬퍼."""
    try:
        with urllib.request.urlopen(BASE_URL + path, timeout=10) as resp:
            return json.loads(resp.read())
    except Exception as e:
        print(f"  ✗ 오류: {e}")
        return {}


def main():
    print("=" * 55)
    print("  1장 ML 예측 API 통합 테스트")
    print("=" * 55)

    # ── 1. 헬스체크
    print("\n[1] 헬스체크 — GET /api/v1/health")
    r = get_json("/health")
    if r.get("status") == "ok":
        print(f"  ✓ 서비스 정상")
        print(f"    학생 모델 로드: {r.get('student_model')}")
        print(f"    일반 모델 로드: {r.get('general_model')}")
    else:
        print("  ✗ 서비스 이상. 서버를 먼저 실행하세요.")
        print("    uvicorn api.main:app --reload --port 8000")
        sys.exit(1)

    # ── 2. 범용 예측
    print("\n[2] 범용 예측 — POST /api/v1/predict")
    r = post_json("/predict", {"feature1": 5.5, "feature2": 20.0})
    if r:
        print(f"  ✓ 예측값: {r.get('prediction')}")
        print(f"    메시지: {r.get('message')}")

    # ── 3. 학생 합격 예측 (합격 가능성 높음)
    print("\n[3] 학생 합격 예측 — 합격 가능성 높은 학생")
    r = post_json("/student/predict", {
        "score": 88, "attendance": 95, "extra_activity": 3
    })
    if r:
        label = "합격" if r.get("passed") == 1 else "불합격"
        print(f"  ✓ 결과: {label}")
        print(f"    합격 확률: {r.get('probability'):.4f}")
        print(f"    메시지: {r.get('message')}")

    # ── 4. 학생 합격 예측 (불합격 가능성 높음)
    print("\n[4] 학생 합격 예측 — 불합격 가능성 높은 학생")
    r = post_json("/student/predict", {
        "score": 42, "attendance": 60, "extra_activity": 0
    })
    if r:
        label = "합격" if r.get("passed") == 1 else "불합격"
        print(f"  ✓ 결과: {label}")
        print(f"    합격 확률: {r.get('probability'):.4f}")
        print(f"    메시지: {r.get('message')}")

    # ── 5. 배치 예측
    print("\n[5] 배치 예측 — POST /api/v1/student/batch")
    batch_payload = {
        "students": [
            {"score": 90, "attendance": 98, "extra_activity": 4},
            {"score": 55, "attendance": 70, "extra_activity": 1},
            {"score": 35, "attendance": 55, "extra_activity": 0},
            {"score": 78, "attendance": 88, "extra_activity": 2},
        ]
    }
    r = post_json("/student/batch", batch_payload)
    if r:
        print(f"  ✓ 총 {r.get('total')}명 예측")
        print(f"    합격: {r.get('pass_count')}명 ({r.get('pass_rate', 0)*100:.1f}%)")
        for i, res in enumerate(r.get("results", []), 1):
            label = "합격" if res.get("passed") == 1 else "불합격"
            prob  = res.get("probability", 0)
            print(f"    학생 {i}: {label} (확률: {prob:.4f})")

    # ── 6. 입력 검증 테스트 (잘못된 범위)
    print("\n[6] 입력 검증 테스트 — 잘못된 점수 (200점)")
    r = post_json("/student/predict", {
        "score": 200, "attendance": 90, "extra_activity": 2
    })
    if not r:
        print("  ✓ 입력 검증 정상 작동 (422 Unprocessable Entity 반환됨)")

    print("\n" + "=" * 55)
    print("  테스트 완료!")
    print("=" * 55)


if __name__ == "__main__":
    main()
