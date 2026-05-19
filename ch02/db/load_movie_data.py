import pandas as pd
import psycopg2.extras
from db.connection import get_db_connection

def load_all_movie_data(data_dir: str = 'data/raw/ml-100k') -> None:
    """MovieLens 100K 전체 데이터를 PostgreSQL에 적재"""

    # 1. 사용자 정보 적재
    users = pd.read_csv(f'{data_dir}/u.user', sep='|',
        names=['user_id','age','gender','occupation','zip'])
    with get_db_connection() as conn:
        cur = conn.cursor()
        recs = [(r.user_id, r.age, r.gender, r.occupation)
                for r in users.itertuples(index=False)]
        psycopg2.extras.execute_values(
            cur,
            'INSERT INTO ml_users (user_id,age,gender,occupation)'
            ' VALUES %s ON CONFLICT DO NOTHING',
            recs
        )
        conn.commit()
    print(f'사용자 {len(recs)}명 적재')

    # 2. 영화 정보 적재
    cols = ['item_id','title','release','video','url'] + [f'g{i}' for i in range(19)]
    movies = pd.read_csv(f'{data_dir}/u.item', sep='|',
                          names=cols, encoding='latin-1')
    genre_names = ['unknown','Action','Adventure','Animation','Children',
                   'Comedy','Crime','Documentary','Drama','Fantasy',
                   'Film-Noir','Horror','Musical','Mystery','Romance',
                   'Sci-Fi','Thriller','War','Western']
    def get_genres(row):
        return '|'.join([genre_names[i] for i in range(19)
                         if row[f'g{i}'] == 1])
    movies['genres'] = movies.apply(get_genres, axis=1)
    with get_db_connection() as conn:
        cur = conn.cursor()
        recs = [(r.item_id, r.title, r.genres)
                for r in movies.itertuples(index=False)]
        psycopg2.extras.execute_values(
            cur,
            'INSERT INTO ml_movies (item_id,title,genres)'
            ' VALUES %s ON CONFLICT DO NOTHING',
            recs
        )
        conn.commit()
    print(f'영화 {len(recs)}편 적재')

    # 3. 평점 데이터 적재
    ratings = pd.read_csv(f'{data_dir}/u.data', sep='\t',
        names=['user_id','item_id','rating','ts'])
    ratings['rated_at'] = pd.to_datetime(ratings['ts'], unit='s')
    # 평점 3.5 이상만 양성 상호작용으로 처리
    pos_ratings = ratings[ratings.rating >= 3.5]
    with get_db_connection() as conn:
        cur = conn.cursor()
        recs = [(r.user_id, r.item_id, r.rating, str(r.rated_at))
                for r in pos_ratings.itertuples(index=False)]
        psycopg2.extras.execute_values(
            cur,
            'INSERT INTO ml_ratings (user_id,item_id,rating,rated_at)'
            ' VALUES %s ON CONFLICT DO NOTHING',
            recs, page_size=500
        )
        conn.commit()
    print(f'평점 {len(recs):,}개 적재 완료')

if __name__ == '__main__':
    load_all_movie_data()