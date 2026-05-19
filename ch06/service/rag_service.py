"""
service/rag_service.py
RAG(Retrieval-Augmented Generation) 서비스
벡터 DB에서 관련 문서를 검색하여 LLM 답변 품질을 향상시킵니다.
"""
import os
from typing import List, Dict, Any, Optional
from service.vector_search_service import search_news, search_products

# OpenAI SDK (pip install openai)
try:
    from openai import OpenAI
    _openai_available = True
except ImportError:
    _openai_available = False
    print("⚠ openai 패키지 미설치. pip install openai 로 설치하세요.")


def build_context(docs: List[Dict[str, Any]], doc_type: str = "news") -> str:
    """
    검색된 문서들을 LLM 프롬프트용 컨텍스트 문자열로 변환.

    Args:
        docs:     search_news() 또는 search_products() 반환값
        doc_type: 'news' 또는 'product'

    Returns:
        포맷팅된 컨텍스트 문자열
    """
    if not docs:
        return "관련 문서를 찾을 수 없습니다."

    parts = []
    for i, doc in enumerate(docs, 1):
        if doc_type == "news":
            part = (
                f"[문서 {i}] 제목: {doc['title']}\n"
                f"카테고리: {doc.get('category', '미분류')}\n"
                f"내용: {doc['content']}\n"
                f"유사도: {doc['similarity']}"
            )
        else:
            part = (
                f"[상품 {i}] 이름: {doc['name']}\n"
                f"카테고리: {doc.get('category', '미분류')}\n"
                f"설명: {doc.get('description', '')}\n"
                f"유사도: {doc['similarity']}"
            )
        parts.append(part)

    return "\n\n".join(parts)


def rag_answer(
    question: str,
    top_k: int = 3,
    model: str = "gpt-4o-mini",
    search_type: str = "news",
) -> Dict[str, Any]:
    """
    RAG 기반 질의응답.

    1. 관련 문서 검색 (pgvector)
    2. 컨텍스트 구성
    3. OpenAI LLM으로 답변 생성

    Args:
        question:    사용자 질문
        top_k:       참조할 문서 수
        model:       사용할 OpenAI 모델명
        search_type: 검색 대상 ('news' 또는 'product')

    Returns:
        {question, answer, sources, model_used}
    """
    if not _openai_available:
        return {
            "question": question,
            "answer":   "OpenAI 패키지가 설치되지 않았습니다. pip install openai 를 실행하세요.",
            "sources":  [],
            "model_used": None,
        }

    # 1. 관련 문서 검색
    if search_type == "product":
        docs = search_products(question, top_k=top_k)
    else:
        docs = search_news(question, top_k=top_k)

    context = build_context(docs, doc_type=search_type)

    # 2. 프롬프트 구성
    system_prompt = (
        "당신은 도움이 되는 AI 어시스턴트입니다. "
        "아래 제공된 컨텍스트를 바탕으로 질문에 답변하세요. "
        "컨텍스트에 없는 내용은 '제공된 문서에는 해당 정보가 없습니다'라고 답변하세요. "
        "답변은 간결하고 명확하게 한국어로 작성하세요."
    )
    user_prompt = (
        f"[컨텍스트]\n{context}\n\n"
        f"[질문] {question}"
    )

    # 3. LLM 답변 생성
    client   = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
    response = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user",   "content": user_prompt},
        ],
        temperature=0.3,
        max_tokens=500,
    )

    answer = response.choices[0].message.content

    return {
        "question": question,
        "answer":   answer,
        "sources": [
            {
                "title"      if search_type == "news" else "name": doc.get("title") or doc.get("name"),
                "category":  doc.get("category"),
                "similarity": doc["similarity"],
            }
            for doc in docs
        ],
        "model_used": model,
    }


# ── 사용 예시 (OpenAI API 키 설정 필요)
if __name__ == "__main__":
    question = "최근 AI 반도체 기술 동향은?"
    print(f"질문: {question}")
    print("=" * 60)

    result = rag_answer(question, top_k=3)
    print(f"답변:\n{result['answer']}")
    print("\n참조 문서:")
    for s in result["sources"]:
        print(f"  - {s.get('title', s.get('name'))} (유사도: {s['similarity']})")
