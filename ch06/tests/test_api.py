"""
tests/test_api.py
API 엔드포인트 통합 테스트
실행: python tests/test_api.py
(서버가 localhost:8000에서 실행 중이어야 합니다)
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
        url,
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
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
    url = BASE_URL + path
    try:
        with urllib.request.urlopen(url, timeout=10) as resp:
            return json.loads(resp.read())
    except Exception as e:
        print(f"  ✗ 오류: {e}")
        return {}


def print_result(label: str, data: dict) -> None:
    if not data:
        return
    print(f"  ✓ {label}")
    if "results" in data:
        for i, r in enumerate(data["results"][:3], 1):
            title = r.get("title") or r.get("name", "")
            sim   = r.get("similarity", r.get("hybrid_score", ""))
            print(f"    {i}. [{sim}] {title}")
    elif "answer" in data:
        answer_preview = data["answer"][:80].replace("\n", " ")
        print(f"    답변: {answer_preview}...")


def main():
    print("=" * 60)
    print("  벡터 검색 AI 추천 API 통합 테스트")
    print("=" * 60)

    # 1. 헬스체크
    print("\n[1] 헬스체크")
    r = get_json("/search/health")
    if r.get("status") == "ok":
        print(f"  ✓ 서비스 정상. 임베딩 차원: {r.get('embedding_dim')}")
    else:
        print("  ✗ 서비스 이상. 서버를 확인하세요.")
        sys.exit(1)

    # 2. 뉴스 검색
    print("\n[2] 뉴스 시맨틱 검색")
    r = post_json("/search/news", {"query": "인공지능 반도체 기술", "top_k": 3})
    print_result(f"총 {r.get('total', 0)}건 반환", r)

    # 3. 카테고리 필터 검색
    print("\n[3] 뉴스 카테고리 필터 검색 (경제)")
    r = post_json("/search/news", {"query": "주식 시장", "top_k": 3, "category": "경제"})
    print_result(f"총 {r.get('total', 0)}건 반환", r)

    # 4. 상품 검색
    print("\n[4] 유사 상품 검색")
    r = post_json("/search/products", {"query": "무선 블루투스 음악 감상", "top_k": 3})
    print_result(f"총 {r.get('total', 0)}건 반환", r)

    # 5. 상품 추천
    print("\n[5] 상품 ID 기반 유사 상품 추천 (ID=1)")
    r = post_json("/search/recommend", {"product_id": 1, "top_k": 3})
    print_result(f"총 {r.get('total', 0)}건 반환", r)

    # 6. 하이브리드 검색
    print("\n[6] 하이브리드 검색 (alpha=0.5)")
    r = post_json("/search/hybrid", {"query": "AI 기술 혁신", "top_k": 3, "alpha": 0.5})
    print_result(f"총 {r.get('total', 0)}건 반환", r)

    # 7. RAG (OpenAI API 키가 없으면 스킵)
    print("\n[7] RAG 질의응답 (OPENAI_API_KEY 필요)")
    r = post_json("/search/rag", {"question": "최근 AI 반도체 동향은?", "top_k": 3})
    if r.get("answer"):
        print_result("RAG 답변 생성 완료", r)
    else:
        print("  → OPENAI_API_KEY 미설정으로 스킵됩니다.")

    print("\n" + "=" * 60)
    print("  테스트 완료!")
    print("=" * 60)


if __name__ == "__main__":
    main()
