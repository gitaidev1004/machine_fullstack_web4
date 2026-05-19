"""
service/text_preprocessor.py
텍스트 전처리 유틸리티 모듈
"""
import re
from typing import Optional


def clean_text(text: str) -> str:
    """
    텍스트 기본 정제.

    처리 항목:
    - HTML 태그 제거
    - URL 제거
    - 이메일 주소 제거
    - 특수문자 정리 (한글, 영어, 숫자, 기본 구두점 유지)
    - 연속 공백 단일화

    Args:
        text: 원본 텍스트

    Returns:
        정제된 텍스트
    """
    if not text or not isinstance(text, str):
        return ""

    # HTML 태그 제거
    text = re.sub(r"<[^>]+>", " ", text)

    # URL 제거
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)

    # 이메일 제거
    text = re.sub(r"\S+@\S+\.\S+", " ", text)

    # 특수문자 제거 (한글, 영어, 숫자, 기본 구두점 유지)
    text = re.sub(r"[^\w\s\.,!?\-\(\)\[\]%·]", " ", text)

    # 연속 공백 단일화
    text = re.sub(r"\s+", " ", text).strip()

    return text


def build_product_text(
    name: str,
    description: str,
    category: Optional[str] = None,
) -> str:
    """
    상품 정보를 하나의 임베딩 입력 텍스트로 결합.

    Args:
        name:        상품명
        description: 상품 설명
        category:    카테고리 (선택)

    Returns:
        결합된 텍스트 문자열
    """
    parts = []
    if category:
        parts.append(f"카테고리: {category}")
    parts.append(f"상품명: {clean_text(name)}")
    parts.append(f"설명: {clean_text(description)}")
    return " | ".join(parts)


def build_news_text(
    title: str,
    content: str,
    category: Optional[str] = None,
) -> str:
    """
    뉴스 기사를 하나의 임베딩 입력 텍스트로 결합.

    Args:
        title:    기사 제목
        content:  기사 본문
        category: 카테고리 (선택)

    Returns:
        결합된 텍스트 문자열
    """
    parts = []
    if category:
        parts.append(f"카테고리: {category}")
    parts.append(f"제목: {clean_text(title)}")
    parts.append(f"내용: {clean_text(content)}")
    return " | ".join(parts)


# ── 사용 예시
if __name__ == "__main__":
    # HTML 포함 텍스트 정제
    raw = "<p>무선 <b>블루투스</b> 이어폰</p>  ANC 지원  https://shop.example.com"
    print("[정제 전]", raw)
    print("[정제 후]", clean_text(raw))
    print()

    # 상품 텍스트 결합
    product_text = build_product_text(
        name="무선 블루투스 이어폰",
        description="ANC 노이즈 캔슬링 탑재, 배터리 30시간, IPX5 방수",
        category="전자기기",
    )
    print("[상품 텍스트]", product_text)
    print()

    # 뉴스 텍스트 결합
    news_text = build_news_text(
        title="삼성전자 AI 반도체 신제품 발표",
        content="삼성전자가 최신 인공지능 반도체 칩을 발표했다.",
        category="기술",
    )
    print("[뉴스 텍스트]", news_text)
