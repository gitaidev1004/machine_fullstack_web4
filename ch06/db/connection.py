"""
db/connection.py
PostgreSQL 데이터베이스 연결 관리 모듈
"""
import os
import psycopg2
from contextlib import contextmanager
from dotenv import load_dotenv

load_dotenv()  # .env 파일 로드

DB_CONFIG = {
    "host":     os.getenv("DB_HOST", "localhost"),
    "port":     int(os.getenv("DB_PORT", 5432)),
    "database": os.getenv("DB_NAME", "vectordb"),
    "user":     os.getenv("DB_USER", "mluser"),
    "password": os.getenv("DB_PASS", "mlpassword"),
}


@contextmanager
def get_db_connection():
    """
    DB 연결을 컨텍스트 매니저로 관리 (자동 close).

    사용 예시:
        with get_db_connection() as conn:
            cur = conn.cursor()
            cur.execute("SELECT 1")
    """
    conn = None
    try:
        conn = psycopg2.connect(**DB_CONFIG)
        yield conn
    except psycopg2.Error as e:
        print(f"[DB 오류] {e}")
        raise
    finally:
        if conn and not conn.closed:
            conn.close()


# ── 연결 테스트
if __name__ == "__main__":
    with get_db_connection() as conn:
        cur = conn.cursor()
        cur.execute("SELECT version();")
        row = cur.fetchone()
        print(f"PostgreSQL 버전: {row[0]}")

        # pgvector 확장 확인
        cur.execute(
            "SELECT extname, extversion FROM pg_extension WHERE extname = 'vector';"
        )
        ext = cur.fetchone()
        if ext:
            print(f"pgvector 확장 활성화됨: v{ext[1]}")
        else:
            print("⚠ pgvector 확장이 비활성화 상태입니다. schema.sql을 실행하세요.")
