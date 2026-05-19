"""
run_pipeline.py
전체 파이프라인을 순서대로 실행하는 편의 스크립트
DB 없이 모델 학습 → 시각화 → API 서버 실행까지 원스텝으로 진행합니다.

사용법:
    python run_pipeline.py                  # 전체 실행
    python run_pipeline.py --step data      # 데이터 준비만
    python run_pipeline.py --step train     # 모델 학습만
    python run_pipeline.py --step serve     # API 서버만
"""

import subprocess
import sys
import os
import argparse


def run(script: str, desc: str) -> bool:
    """Python 스크립트 실행"""
    print(f'\n{"="*60}')
    print(f'[실행] {desc}')
    print(f'       python {script}')
    print('='*60)
    result = subprocess.run([sys.executable, script])
    if result.returncode != 0:
        print(f'\n[오류] {script} 실행 실패 (코드: {result.returncode})')
        return False
    print(f'\n[완료] {desc}')
    return True


def step_data():
    """데이터 준비 단계"""
    steps = [
        ('notebooks/generate_sample_data.py', '샘플 데이터 생성'),
        ('notebooks/05_online_retail_eda.py', 'EDA (탐색적 분석)'),
        ('notebooks/06_preprocessing.py',     '데이터 전처리'),
        ('notebooks/07_rfm_features.py',       'RFM 특성 추출'),
    ]
    for script, desc in steps:
        if not run(script, desc):
            return False
    return True


def step_train():
    """모델 학습 단계"""
    steps = [
        ('notebooks/02_kmeans_optimal_k.py',        '최적 K 탐색'),
        ('notebooks/03_hierarchical_clustering.py',  '계층적 군집화 검증'),
        ('model/clustering/kmeans_model.py',          'K-Means 모델 학습'),
        ('notebooks/04_cluster_visualization.py',    '군집 결과 시각화'),
        ('notebooks/08_vip_analysis.py',             'VIP 고객 분석'),
    ]
    for script, desc in steps:
        if not run(script, desc):
            return False
    return True


def step_serve():
    """API 서버 실행"""
    print('\n' + '='*60)
    print('[실행] FastAPI 서버 시작')
    print('       uvicorn api.main:app --reload --port 8000')
    print('='*60)
    print('\nSwagger UI: http://localhost:8000/docs')
    print('Health    : http://localhost:8000/health')
    print('\nCtrl+C 로 서버를 중지할 수 있습니다.\n')
    os.system('uvicorn api.main:app --reload --host 0.0.0.0 --port 8000')


def main():
    parser = argparse.ArgumentParser(
        description='3장 고객 세분화 파이프라인 실행'
    )
    parser.add_argument(
        '--step',
        choices=['data', 'train', 'serve', 'all'],
        default='all',
        help='실행할 단계 (기본: all)',
    )
    args = parser.parse_args()

    print('\n' + '='*60)
    print('  AI 머신러닝 풀스택 웹 서비스 개발')
    print('  3장. 고객 세분화 및 마케팅 자동화 시스템')
    print('='*60)

    if args.step in ('data', 'all'):
        if not step_data():
            print('\n[중단] 데이터 준비 단계에서 오류가 발생했습니다.')
            sys.exit(1)

    if args.step in ('train', 'all'):
        if not step_train():
            print('\n[중단] 모델 학습 단계에서 오류가 발생했습니다.')
            sys.exit(1)

    if args.step in ('serve', 'all'):
        step_serve()


if __name__ == '__main__':
    main()
