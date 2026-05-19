"""
service/embedding_cache.py
Redis 기반 임베딩 캐시 — 반복 쿼리 응답 시간 최적화
"""
import os
import json
import hashlib
import numpy as np
from typing import Optional

try:
    import redis
    _redis_available = True
except ImportError:
    _redis_available = False


class EmbeddingCache:
    """
    Redis를 이용한 임베딩 벡터 캐시.

    동일 쿼리가 반복될 때 모델 추론을 건너뛰고
    캐시된 벡터를 반환하여 응답 속도를 향상시킵니다.

    Args:
        host: Redis 서버 호스트
        port: Redis 서버 포트
        db:   Redis DB 번호
        ttl:  캐시 유효 시간 (초, 기본 3600초 = 1시간)
    """

    def __init__(
        self,
        host: str = "localhost",
        port: int = 6379,
        db:   int = 0,
        ttl:  int = 3600,
    ):
        self.ttl = ttl
        self._available = False

        if not _redis_available:
            print("⚠ redis 패키지 미설치. pip install redis 로 설치하세요.")
            return

        try:
            self._redis = redis.Redis(
                host=host, port=port, db=db,
                decode_responses=False,
                socket_connect_timeout=2,
            )
            self._redis.ping()
            self._available = True
            print(f"[EmbeddingCache] Redis 연결 성공 ({host}:{port})")
        except Exception as e:
            print(f"⚠ Redis 연결 실패: {e}. 캐시 비활성화 상태로 실행합니다.")

    @property
    def available(self) -> bool:
        return self._available

    def _make_key(self, text: str, model_name: str) -> str:
        """캐시 키 생성 (텍스트 + 모델명 MD5 해시)."""
        content = f"{model_name}:{text}"
        return "emb:" + hashlib.md5(content.encode("utf-8")).hexdigest()

    def get(self, text: str, model_name: str) -> Optional[np.ndarray]:
        """
        캐시에서 임베딩 조회.

        Returns:
            캐시 히트 시 NumPy 배열, 미스 시 None
        """
        if not self._available:
            return None

        key  = self._make_key(text, model_name)
        data = self._redis.get(key)
        if data is not None:
            return np.array(json.loads(data), dtype=np.float32)
        return None

    def set(
        self,
        text:       str,
        model_name: str,
        embedding:  np.ndarray,
    ) -> bool:
        """
        임베딩을 캐시에 저장.

        Returns:
            저장 성공 시 True
        """
        if not self._available:
            return False

        key  = self._make_key(text, model_name)
        data = json.dumps(embedding.tolist())
        self._redis.setex(key, self.ttl, data)
        return True

    def delete(self, text: str, model_name: str) -> bool:
        """특정 캐시 항목 삭제."""
        if not self._available:
            return False
        key = self._make_key(text, model_name)
        return bool(self._redis.delete(key))

    def flush(self) -> bool:
        """모든 임베딩 캐시 삭제 (emb: 접두어 키만)."""
        if not self._available:
            return False
        keys = self._redis.keys("emb:*")
        if keys:
            self._redis.delete(*keys)
        return True

    def stats(self) -> dict:
        """캐시 통계 정보."""
        if not self._available:
            return {"available": False}
        keys_count = len(self._redis.keys("emb:*"))
        info = self._redis.info("memory")
        return {
            "available":      True,
            "cached_embeddings": keys_count,
            "used_memory_mb": round(info.get("used_memory", 0) / 1024 / 1024, 2),
        }


# ── 전역 캐시 인스턴스
_cache: Optional[EmbeddingCache] = None


def get_cache() -> EmbeddingCache:
    """캐시 싱글톤 반환."""
    global _cache
    if _cache is None:
        _cache = EmbeddingCache(
            host=os.getenv("REDIS_HOST", "localhost"),
            port=int(os.getenv("REDIS_PORT", 6379)),
        )
    return _cache


def cached_encode(text: str, model_name: str, model) -> np.ndarray:
    """
    캐시를 활용한 임베딩 인코딩.
    캐시 히트 시 모델 추론을 건너뜁니다.

    Args:
        text:       인코딩할 텍스트
        model_name: 모델 이름 (캐시 키 구분용)
        model:      SentenceTransformer 인스턴스

    Returns:
        임베딩 벡터 (NumPy 배열)
    """
    cache = get_cache()

    # 캐시 히트 확인
    cached = cache.get(text, model_name)
    if cached is not None:
        return cached

    # 캐시 미스 → 모델 추론
    emb = model.encode(text, normalize_embeddings=True, convert_to_numpy=True)
    emb = emb.astype(np.float32)

    # 캐시 저장
    cache.set(text, model_name, emb)

    return emb


# ── 사용 예시
if __name__ == "__main__":
    cache = EmbeddingCache()

    if cache.available:
        print("캐시 통계:", cache.stats())
    else:
        print("Redis가 실행 중이지 않습니다. Docker로 실행:")
        print("  docker run -d --name redis -p 6379:6379 redis:7-alpine")
