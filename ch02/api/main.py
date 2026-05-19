from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from api.routers import recommend, movie_recommend

app = FastAPI(
    title='그래프 기반 추천 서비스 API',
    description='Node2Vec / GNN 기반 그래프 추천 REST API — 2장 실습',
    version='1.0.0',
)

# CORS 설정 (웹 UI에서 API 호출 허용)
app.add_middleware(
    CORSMiddleware,
    allow_origins=['*'],
    allow_methods=['*'],
    allow_headers=['*'],
)

# 라우터 등록
app.include_router(recommend.router,       prefix='/api/v1')
app.include_router(movie_recommend.router, prefix='/api/v1')


@app.on_event('startup')
async def startup():
    """서버 시작 시 모델 미리 로드 (첫 요청 지연 방지)"""
    print('서버 시작 — 모델 로딩 중...')
    try:
        from service.movie_service import get_word_vectors
        wv = get_word_vectors()
        print(f'Node2Vec 모델 로드 완료: {len(wv.index_to_key)}개 노드')
    except Exception as e:
        print(f'모델 로드 경고: {e} (학습 후 재시작 필요)')


@app.get('/', tags=['기본'])
async def root():
    return {
        'message': '그래프 기반 추천 API 서버',
        'docs':    '/docs',
        'redoc':   '/redoc',
    }


@app.get('/health', tags=['기본'])
async def health():
    return {'status': 'ok', 'version': '1.0.0'}
