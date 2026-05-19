"""
service/embedding_pipeline.py
대용량 데이터 배치 임베딩 파이프라인
"""
import os
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer
from service.text_preprocessor import clean_text, build_product_text, build_news_text

MODEL_NAME = os.getenv("EMBEDDING_MODEL", "paraphrase-multilingual-MiniLM-L12-v2")


class EmbeddingPipeline:
    """
    텍스트 데이터를 배치 단위로 임베딩하는 파이프라인 클래스.

    Args:
        model_name: HuggingFace 모델 이름 또는 로컬 경로
    """

    def __init__(self, model_name: str = MODEL_NAME):
        print(f"[EmbeddingPipeline] 모델 로드 중: {model_name}")
        self.model      = SentenceTransformer(model_name)
        self.model_name = model_name
        self.dim        = self.model.get_sentence_embedding_dimension()
        print(f"[EmbeddingPipeline] 로드 완료. 임베딩 차원: {self.dim}")

    def embed_texts(
        self,
        texts: list,
        batch_size: int = 64,
        show_progress: bool = True,
    ) -> np.ndarray:
        """
        텍스트 리스트를 임베딩.

        Args:
            texts:         임베딩할 텍스트 리스트
            batch_size:    배치 크기 (GPU 메모리에 맞게 조절)
            show_progress: tqdm 진행 바 표시 여부

        Returns:
            shape (n, dim) 의 float32 NumPy 배열
        """
        print(f"[EmbeddingPipeline] {len(texts)}건 임베딩 시작...")
        embeddings = self.model.encode(
            texts,
            batch_size=batch_size,
            show_progress_bar=show_progress,
            normalize_embeddings=True,   # L2 정규화
            convert_to_numpy=True,
        )
        return embeddings.astype(np.float32)

    def embed_dataframe(
        self,
        df: pd.DataFrame,
        text_col: str,
        batch_size: int = 64,
    ) -> np.ndarray:
        """
        DataFrame의 특정 컬럼을 임베딩.

        Args:
            df:       입력 DataFrame
            text_col: 임베딩할 텍스트 컬럼 이름
            batch_size: 배치 크기

        Returns:
            shape (n, dim) 의 NumPy 배열
        """
        texts = df[text_col].apply(clean_text).tolist()
        return self.embed_texts(texts, batch_size)

    def embed_products(
        self,
        df: pd.DataFrame,
        batch_size: int = 64,
    ) -> np.ndarray:
        """
        상품 데이터프레임을 전처리 후 임베딩.
        name, description, category 컬럼을 결합하여 임베딩합니다.

        Args:
            df: 'name', 'description', 'category' 컬럼 포함 DataFrame
            batch_size: 배치 크기

        Returns:
            shape (n, dim) 의 NumPy 배열
        """
        texts = [
            build_product_text(
                row["name"],
                row.get("description", ""),
                row.get("category"),
            )
            for _, row in df.iterrows()
        ]
        return self.embed_texts(texts, batch_size)

    def embed_news(
        self,
        df: pd.DataFrame,
        batch_size: int = 64,
    ) -> np.ndarray:
        """
        뉴스 데이터프레임을 전처리 후 임베딩.
        title, content, category 컬럼을 결합하여 임베딩합니다.

        Args:
            df: 'title', 'content', 'category' 컬럼 포함 DataFrame
            batch_size: 배치 크기

        Returns:
            shape (n, dim) 의 NumPy 배열
        """
        texts = [
            build_news_text(
                row["title"],
                row.get("content", ""),
                row.get("category"),
            )
            for _, row in df.iterrows()
        ]
        return self.embed_texts(texts, batch_size)


# ── 실행 스크립트
if __name__ == "__main__":
    pipeline = EmbeddingPipeline()

    os.makedirs("data/processed", exist_ok=True)

    # 뉴스 데이터 임베딩
    news_df  = pd.read_csv("data/raw/news.csv")
    news_emb = pipeline.embed_news(news_df)
    np.save("data/processed/news_embeddings.npy", news_emb)
    print(f"뉴스 임베딩 저장: {news_emb.shape} → data/processed/news_embeddings.npy")

    # 상품 데이터 임베딩
    prod_df  = pd.read_csv("data/raw/products.csv")
    prod_emb = pipeline.embed_products(prod_df)
    np.save("data/processed/product_embeddings.npy", prod_emb)
    print(f"상품 임베딩 저장: {prod_emb.shape} → data/processed/product_embeddings.npy")

    # DB 삽입
    from db.vector_store import insert_news_embeddings, insert_product_embeddings

    insert_news_embeddings(news_df, news_emb)
    insert_product_embeddings(prod_df, prod_emb)
    print("DB 삽입 완료!")
