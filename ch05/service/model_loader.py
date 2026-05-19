"""
스레드 안전한 MLflow 모델 레지스트리 로더 (싱글톤 패턴)
파일: service/model_loader.py
"""

import mlflow.sklearn
import mlflow
from mlflow.tracking import MlflowClient
from threading import Lock
import logging
import os
from dotenv import load_dotenv

load_dotenv()
logger = logging.getLogger(__name__)

MLFLOW_URI  = os.getenv('MLFLOW_TRACKING_URI', 'http://localhost:5000')
MODEL_NAME  = os.getenv('MODEL_NAME', 'HousingPricePredictor')

mlflow.set_tracking_uri(MLFLOW_URI)
client = MlflowClient()


class ModelRegistry:
    """
    스레드 안전한 모델 레지스트리 싱글톤.
    로드된 모델을 메모리에 캐시하여 반복 요청 시 빠르게 반환합니다.
    """
    _instance = None
    _lock = Lock()

    def __new__(cls):
        if cls._instance is None:
            with cls._lock:
                if cls._instance is None:
                    cls._instance = super().__new__(cls)
                    cls._instance._models = {}           # 캐시: {버전: 모델}
                    cls._instance._current_version = None
        return cls._instance

    def load_model(self, version: str = 'Production'):
        """
        모델 로드. 이미 캐시된 버전이 있으면 즉시 반환합니다.

        Parameters
        ----------
        version : 'Production', 'Staging', 또는 숫자 버전 문자열 ('1', '2', ...)
        """
        if version in self._models:
            return self._models[version]

        if version in ('Production', 'Staging', 'Archived'):
            uri = f'models:/{MODEL_NAME}/{version}'
        else:
            uri = f'models:/{MODEL_NAME}/{version}'

        try:
            model = mlflow.sklearn.load_model(uri)
            self._models[version] = model
            self._current_version = version
            logger.info(f'모델 로드 완료: {MODEL_NAME} v{version}')
            return model
        except Exception as e:
            logger.error(f'모델 로드 실패 ({uri}): {e}')
            raise

    def reload_production(self):
        """
        Production 모델을 강제 재로드합니다.
        서버 재시작 없이 최신 Production 모델로 전환할 때 사용합니다.
        """
        if 'Production' in self._models:
            del self._models['Production']
        logger.info('Production 모델 캐시 삭제 후 재로드')
        return self.load_model('Production')

    def get_available_versions(self) -> list:
        """레지스트리에 등록된 모든 버전 정보를 반환합니다."""
        try:
            versions = client.search_model_versions(f"name='{MODEL_NAME}'")
            return [
                {
                    'version': v.version,
                    'stage':   v.current_stage,
                    'run_id':  v.run_id[:8] + '...',
                }
                for v in sorted(versions, key=lambda x: int(x.version), reverse=True)
            ]
        except Exception as e:
            logger.error(f'버전 조회 실패: {e}')
            return []

    @property
    def loaded_versions(self) -> list:
        """현재 캐시에 로드된 버전 목록"""
        return list(self._models.keys())


# 전역 싱글톤 인스턴스
registry = ModelRegistry()
