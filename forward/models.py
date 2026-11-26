"""순방향 대리모델 레지스트리.

공통 규칙 (가이드라인 2.3, 3.2 고정 조건)
- 입력은 59개 원본 적재율 그대로. 특징 변환(다항, 합계 등) 없음.
  표준화(StandardScaler)는 모델 내부 전처리로만 쓰고, 학습 데이터로만 fit 한다.
- 하이퍼파라미터는 권장값 우선. 조정이 필요한 모델은 '학습 데이터 안'의 검증셋/CV 로만 고른다.
  (테스트셋은 이 파일 어디에서도 보지 않음)
- 모든 모델은 fit(X, y) / predict(X) 인터페이스, y 는 (n, 6).

모델 이름 -> build(name, seed, n_jobs) 로 생성.
"""
import warnings

import numpy as np
from sklearn.base import BaseEstimator, RegressorMixin, clone
from sklearn.compose import TransformedTargetRegressor
from sklearn.model_selection import KFold, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from common import config as C

# lightgbm 4.6+ 의 eval_set 사용 중단 예고 경고 (동작에는 영향 없음, 구버전 호환을 위해 eval_set 유지)
warnings.filterwarnings("ignore", message=".*eval_set.*deprecated.*")
warnings.filterwarnings("ignore", message="X does not have valid feature names")
# GPR: 영향이 작은 탱크의 length scale 이 상한(1e3)에 붙는 것은 정상(=그 탱크 무시)
warnings.filterwarnings("ignore", message=".*length_scale is close to the specified upper bound.*")

# 가이드라인 비교 대상(LightGBM 기준선, MLP, Ridge, Lasso, GPR) + 추가 후보(SVR, Stacking, RF)
ALL_MODELS = ["lightgbm", "ridge", "lasso", "mlp", "gpr", "svr", "stacking", "rf"]
DEFAULT_MODELS = ["lightgbm", "ridge", "lasso", "mlp", "gpr", "svr", "stacking"]
BASELINE = "lightgbm"

# 권장값 (선행연구·라이브러리 권장 기본값). 바꾸면 모든 반복에 동일 적용.
LGBM_PARAMS = dict(learning_rate=0.05, num_leaves=31, min_child_samples=20, subsample=0.8,
                   subsample_freq=1, colsample_bytree=0.8, reg_lambda=0.0, verbose=-1)
LGBM_MAX_TREES, LGBM_EARLY_STOP = 5000, 100
RIDGE_ALPHAS = np.logspace(-4, 4, 17)
LASSO_ALPHAS = np.logspace(-5, 0, 50)              # y 표준화 기준 (sklearn 버전 무관하게 고정 격자)
MLP_PARAMS = dict(hidden_layer_sizes=(128, 128), activation="relu", solver="adam",
                  learning_rate_init=1e-3, alpha=1e-4, max_iter=2000, early_stopping=True,
                  validation_fraction=C.INNER_VAL_FRAC, n_iter_no_change=30)
SVR_C_GRID, SVR_EPS = [1.0, 10.0, 100.0], 0.01     # y 표준화 기준
GPR_OPT_SUBSET = 500    # 커널 HP(59개 length scale) 최적화에 쓰는 학습 데이터 부분집합 크기. 키우면 정확↑, 시간 O(m^3)
RF_PARAMS = dict(n_estimators=300, max_features=1 / 3, min_samples_leaf=1)


def y_scaled(reg):
    """y 를 출력별 표준화해 학습하고 예측은 원래 단위로 복원."""
    return TransformedTargetRegressor(regressor=reg, transformer=StandardScaler())


class PerOutput(BaseEstimator, RegressorMixin):
    """단일 출력 모델을 출력 6개에 각각 학습. predict 는 순차 호출(단건 추론 시간이 모델 비용에 가깝게)."""

    def __init__(self, estimator, n_jobs=1):
        self.estimator = estimator
        self.n_jobs = n_jobs

    def fit(self, X, y):
        if self.n_jobs == 1:
            self.estimators_ = [clone(self.estimator).fit(X, y[:, j]) for j in range(y.shape[1])]
        else:
            from joblib import Parallel, delayed
            self.estimators_ = Parallel(n_jobs=self.n_jobs)(
                delayed(clone(self.estimator).fit)(X, y[:, j]) for j in range(y.shape[1]))
        return self

    def predict(self, X):
        return np.column_stack([e.predict(X) for e in self.estimators_])


class LGBMEarlyStop(BaseEstimator, RegressorMixin):
    """LightGBM 1출력. 학습 데이터 내부 검증셋으로 트리 수를 정한 뒤 전체 학습 데이터로 다시 학습."""

    def __init__(self, seed=0, n_jobs=-1, linear_tree=False):
        self.seed = seed
        self.n_jobs = n_jobs
        self.linear_tree = linear_tree

    def fit(self, X, y):
        from lightgbm import LGBMRegressor, early_stopping, log_evaluation
        P = {**LGBM_PARAMS, **({"linear_tree": True} if self.linear_tree else {})}
        Xa, Xv, ya, yv = train_test_split(X, y, test_size=C.INNER_VAL_FRAC, random_state=self.seed)
        m = LGBMRegressor(n_estimators=LGBM_MAX_TREES, random_state=self.seed, n_jobs=self.n_jobs, **P)
        m.fit(Xa, ya, eval_set=[(Xv, yv)],
              callbacks=[early_stopping(LGBM_EARLY_STOP, verbose=False), log_evaluation(0)])
        self.best_iter_ = int(m.best_iteration_ or LGBM_MAX_TREES)
        self.model_ = LGBMRegressor(n_estimators=self.best_iter_, random_state=self.seed,
                                    n_jobs=self.n_jobs, **P).fit(X, y)
        return self

    def predict(self, X):
        return self.model_.predict(X)


class SVRInnerVal(BaseEstimator, RegressorMixin):
    """RBF SVR 1출력. C 를 학습 데이터 내부 검증셋으로 고른 뒤 전체로 재학습. (X, y 는 이미 표준화됨)"""

    def __init__(self, seed=0):
        self.seed = seed

    def fit(self, X, y):
        from sklearn.svm import SVR
        Xa, Xv, ya, yv = train_test_split(X, y, test_size=C.INNER_VAL_FRAC, random_state=self.seed)
        score = {c: np.abs(SVR(C=c, epsilon=SVR_EPS, cache_size=1000).fit(Xa, ya).predict(Xv) - yv).mean()
                 for c in SVR_C_GRID}
        self.C_ = min(score, key=score.get)
        self.model_ = SVR(C=self.C_, epsilon=SVR_EPS, cache_size=1000).fit(X, y)
        return self

    def predict(self, X):
        return self.model_.predict(X)


class GPRSubsetOpt(BaseEstimator, RegressorMixin):
    """GPR 1출력. ARD-RBF + White 커널의 HP 를 학습 데이터 부분집합(GPR_OPT_SUBSET)으로 최적화하고,
    고정된 커널로 전체 학습 데이터에 적합 (n=10,000 에서 HP 최적화를 전량으로 하면 메모리·시간이 과도함)."""

    def __init__(self, seed=0):
        self.seed = seed

    def fit(self, X, y):
        from sklearn.gaussian_process import GaussianProcessRegressor
        from sklearn.gaussian_process.kernels import RBF, ConstantKernel, WhiteKernel
        d = X.shape[1]
        kernel = (ConstantKernel(1.0, (1e-3, 1e3)) * RBF(np.full(d, np.sqrt(d)), (1e-2, 1e3))
                  + WhiteKernel(1e-3, (1e-8, 1e0)))
        rng = np.random.default_rng(self.seed)
        idx = rng.choice(len(X), min(GPR_OPT_SUBSET, len(X)), replace=False)
        opt = GaussianProcessRegressor(kernel, normalize_y=True, n_restarts_optimizer=0,
                                       random_state=self.seed).fit(X[idx], y[idx])
        self.kernel_ = opt.kernel_
        self.model_ = GaussianProcessRegressor(self.kernel_, normalize_y=True, optimizer=None).fit(X, y)
        # L_(n x n 촐레스키 행렬)는 예측 분산(return_std)에만 쓰인다. 평균 예측에는 X_train_, alpha_ 만 필요하므로
        # 버려서 '예측에 필요한 모델 크기'를 측정한다 (n=10,000 에서 출력당 800 MB -> 약 0.9 MB).
        self.model_.L_ = None
        return self

    def predict(self, X):
        return self.model_.predict(X)


def build(name, seed, n_jobs=-1):
    """seed 는 반복 번호. 모델 내부 난수(초기값, 내부 검증 분할 등)에 사용."""
    from sklearn.linear_model import LassoCV, RidgeCV
    scale = StandardScaler
    if name == "lightgbm":
        return PerOutput(LGBMEarlyStop(seed=seed, n_jobs=n_jobs), n_jobs=1)
    if name == "ridge":
        return y_scaled(make_pipeline(scale(), RidgeCV(alphas=RIDGE_ALPHAS, alpha_per_target=True)))
    if name == "lasso":
        cv = KFold(5, shuffle=True, random_state=seed)
        return y_scaled(make_pipeline(scale(), PerOutput(
            LassoCV(alphas=LASSO_ALPHAS, cv=cv, max_iter=20000, random_state=seed), n_jobs=n_jobs)))
    if name == "mlp":
        from sklearn.neural_network import MLPRegressor
        return y_scaled(make_pipeline(scale(), MLPRegressor(batch_size=128, random_state=seed, **MLP_PARAMS)))
    if name == "gpr":
        return make_pipeline(scale(), PerOutput(GPRSubsetOpt(seed=seed), n_jobs=1))
    if name == "svr":
        return y_scaled(make_pipeline(scale(), PerOutput(SVRInnerVal(seed=seed), n_jobs=n_jobs)))
    if name == "stacking":
        from lightgbm import LGBMRegressor
        from sklearn.ensemble import StackingRegressor
        from sklearn.svm import SVR
        base = [("ridge", make_pipeline(scale(), RidgeCV(alphas=RIDGE_ALPHAS))),
                ("lgbm", LGBMRegressor(n_estimators=1000, random_state=seed, n_jobs=1, **LGBM_PARAMS)),
                ("svr", make_pipeline(scale(), SVR(C=10.0, epsilon=SVR_EPS, cache_size=1000)))]
        st = StackingRegressor(base, final_estimator=RidgeCV(alphas=RIDGE_ALPHAS),
                               cv=KFold(5, shuffle=True, random_state=seed))
        return y_scaled(PerOutput(st, n_jobs=n_jobs))
    if name == "rf":
        from sklearn.ensemble import RandomForestRegressor
        return RandomForestRegressor(random_state=seed, n_jobs=n_jobs, **RF_PARAMS)
    raise ValueError(f"알 수 없는 모델: {name} (가능: {ALL_MODELS})")


def describe():
    """run_config.json 에 남길 하이퍼파라미터 요약."""
    return {"lightgbm": {**LGBM_PARAMS, "max_trees": LGBM_MAX_TREES, "early_stop": LGBM_EARLY_STOP,
                         "tree_count": "inner-val early stopping, then refit on all training data"},
            "ridge": {"alphas": "logspace(-4,4,17)", "selection": "LOO-CV per output (RidgeCV)"},
            "lasso": {"alphas": "logspace(-5,0,50)", "selection": "5-fold CV per output (LassoCV)"},
            "mlp": {**{k: v for k, v in MLP_PARAMS.items()}, "batch_size": 128},
            "gpr": {"kernel": "C*RBF(ARD)+White", "hp_opt_subset": GPR_OPT_SUBSET, "normalize_y": True},
            "svr": {"kernel": "rbf", "gamma": "scale", "C_grid": SVR_C_GRID, "epsilon": SVR_EPS,
                    "selection": "inner-val per output, then refit"},
            "stacking": {"base": ["ridge", "lgbm(1000 trees)", "svr(C=10)"], "final": "RidgeCV", "cv": 5},
            "rf": RF_PARAMS}


# ------------------------------------------------------------------ 모델 복잡도 (표현력 비교용)
def _inner(est):
    """TransformedTargetRegressor / Pipeline 껍질을 벗겨 실제 학습된 모델을 꺼낸다."""
    from sklearn.pipeline import Pipeline
    while True:
        if isinstance(est, TransformedTargetRegressor):
            est = est.regressor_
        elif isinstance(est, Pipeline):
            est = est.steps[-1][1]
        else:
            return est


def _leaves(lgbm_model, linear=False):
    """잎 수. linear=True 면 잎마다 (선형 계수 수 + 1) 을 실제 덤프에서 센다."""
    trees = lgbm_model.booster_.dump_model()["tree_info"]
    if not linear:
        return sum(t["num_leaves"] for t in trees)
    def walk(node):
        if "leaf_value" in node:
            return len(node.get("leaf_coeff", [])) + 1
        return walk(node["left_child"]) + walk(node["right_child"])
    return sum(walk(t["tree_structure"]) for t in trees)


def _count(est):
    """학습된 모델 하나의 자유 파라미터 수 (대략). 반환: (파라미터 수, 트리 수)"""
    from sklearn.ensemble import RandomForestRegressor, StackingRegressor
    from sklearn.linear_model import LassoCV, RidgeCV
    from sklearn.neural_network import MLPRegressor
    est = _inner(est)
    if isinstance(est, PerOutput):
        r = [_count(e) for e in est.estimators_]
        return sum(a for a, _ in r), sum(b for _, b in r)
    if isinstance(est, LGBMEarlyStop):                       # 잎 하나 = 값 1개 (linear_tree면 잎마다 선형식)
        return _leaves(est.model_, linear=est.linear_tree), est.best_iter_
    if isinstance(est, RidgeCV):
        return est.coef_.size + np.size(est.intercept_), 0
    if isinstance(est, LassoCV):                            # 0이 아닌 계수만
        return int(np.count_nonzero(est.coef_)) + 1, 0
    if isinstance(est, MLPRegressor):
        return sum(w.size for w in est.coefs_) + sum(b.size for b in est.intercepts_), 0
    if isinstance(est, GPRSubsetOpt):                       # 비모수: 학습점마다 가중치 1개 + 커널 HP
        return est.model_.alpha_.size + est.kernel_.theta.size, 0
    if isinstance(est, SVRInnerVal):                        # 서포트 벡터마다 가중치 1개
        return len(est.model_.support_) + 1, 0
    if isinstance(est, StackingRegressor):
        r = [_count(e) for e in est.estimators_] + [_count(est.final_estimator_)]
        return sum(a for a, _ in r), sum(b for _, b in r)
    if isinstance(est, RandomForestRegressor):
        return sum(t.tree_.n_leaves for t in est.estimators_), len(est.estimators_)
    if hasattr(est, "booster_"):                            # Stacking 안의 LGBMRegressor
        return _leaves(est), est.booster_.num_trees()
    if hasattr(est, "support_"):                            # Stacking 안의 SVR
        return len(est.support_) + 1, 0
    return np.nan, np.nan


def complexity(model):
    try:
        return _count(model)
    except Exception:
        return np.nan, np.nan
