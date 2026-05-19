from psycopg2 import pool
from contextlib import contextmanager
from dotenv import load_dotenv
import os

load_dotenv()

# 커넥션 풀 생성 (최소 2개, 최대 10개)
_pool = pool.ThreadedConnectionPool(
    minconn=2,
    maxconn=10,
    host=os.getenv('DB_HOST', 'localhost'),
    port=int(os.getenv('DB_PORT', 5432)),
    database=os.getenv('DB_NAME', 'mldb'),
    user=os.getenv('DB_USER', 'mluser'),
    password=os.getenv('DB_PASS', 'mlpassword'),
)

@contextmanager
def get_pooled_connection():
    """풀에서 커넥션을 빌리고, 블록 종료 시 자동 반납"""
    conn = None
    try:
        conn = _pool.getconn()
        yield conn
    except Exception as e:
        if conn:
            conn.rollback()
        raise
    finally:
        if conn:
            _pool.putconn(conn)  # 풀에 반납

def close_all_connections():
    """서버 종료 시 모든 커넥션 해제"""
    _pool.closeall()
    print('모든 DB 커넥션 종료')