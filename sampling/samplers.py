"""입력 공간 샘플러. 입력 공간은 가이드라인 3.1 정의대로 59개 탱크 적재율 각각 0~100% (독립).

- random : 각 탱크를 독립 균등분포에서 추출 (가이드라인 기준선, 예비실험용)
- sobol  : scrambled Sobol (59차원). 반복마다 scramble 시드를 바꿔 독립 반복(RQMC)이 되게 함.
           앞에서 n개를 자르면 예산 0.5N, N, 2N 이 같은 수열의 접두어(prefix)가 됨 (작은 예산 데이터가 큰 예산에 포함).
"""
import math
import warnings

import numpy as np
from scipy.stats import qmc

D = 59


def random_design(n, seed):
    return np.random.default_rng(seed).uniform(0.0, 100.0, size=(n, D))


def sobol_design(n, seed):
    m = max(1, math.ceil(math.log2(n)))
    with warnings.catch_warnings():   # 2^m 으로 뽑은 뒤 앞 n개만 쓰므로 balance 경고는 무시
        warnings.simplefilter("ignore")
        u = qmc.Sobol(d=D, scramble=True, seed=seed).random_base2(m=m)[:n]
    return u * 100.0


SAMPLERS = {"random": random_design, "sobol": sobol_design, "test": random_design}
PREFIX = {"random": "RND", "sobol": "SOB", "test": "TST"}


def uniformity(X, n_max=1024, n_pairs=200, seed=0):
    """균일성 지표 (59차원 전체 discrepancy는 차원이 커서 설계 간 차이가 거의 안 보이므로 투영으로 봄).
    d1      : 1차원 star discrepancy(KS 통계량) 탱크 평균: 각 탱크 적재율이 0~100을 얼마나 고르게 덮는가
    cd2_2d  : 무작위 2차원 투영 n_pairs 개의 centered L2 discrepancy 평균: 탱크 쌍 조합의 균형
    min_dist: 59차원 최소 점간 거리 (0~1 스케일)
    모두 앞 n_max 개 기준. d1, cd2_2d 는 작을수록, min_dist 는 클수록 균일."""
    from scipy.spatial.distance import pdist
    U = X[:n_max] / 100.0
    n = len(U)
    s = np.sort(U, axis=0)
    i = np.arange(1, n + 1)[:, None]
    d1 = np.maximum(i / n - s, s - (i - 1) / n).max(0).mean()
    rng = np.random.default_rng(seed)
    pairs = [rng.choice(D, 2, replace=False) for _ in range(n_pairs)]
    cd2 = np.mean([qmc.discrepancy(U[:, p], method="CD") for p in pairs])
    return {"d1": float(d1), "cd2_2d": float(cd2), "min_dist": float(pdist(U).min())}
