"""데이터 선택, 평가 지표, 1회 실험(모델 x 예산 x 시드) 실행·기록. pilot.py 와 run.py 가 공유."""
import io
import json
import time
from datetime import datetime

import joblib
import numpy as np
import pandas as pd

from common import config as C
from common.io import load_dataset
from forward import models as M

ATT_IDX = [C.OUTPUT_COLS.index(c) for c in C.ATTITUDE_COLS]
TOL = np.array([C.SUCCESS_TOL[c] for c in C.ATTITUDE_COLS])


# ------------------------------------------------------------------ 데이터
class Data:
    """학습 풀 + 공통 테스트셋(+선택: 운항 조건 테스트셋). 학습/테스트 입력 중복이 없는지 검사."""

    def __init__(self, train_name):
        self.train_name = train_name
        self.pool = load_dataset(train_name)
        self.tests = {"test": load_dataset("test_random")}
        if (C.DATASET_DIR / f"{C.OPS_TEST}.csv").exists():
            self.tests["ops"] = load_dataset(C.OPS_TEST)
        self.reps = sorted(self.pool["rep"].unique())
        key = lambda d: set(map(bytes, np.round(d[C.TANK_COLS].to_numpy(), 3).astype(np.float32)))
        tr = key(self.pool)
        for k, t in self.tests.items():
            overlap = len(tr & key(t))
            assert overlap == 0, f"학습 풀과 {k} 테스트셋에 같은 입력이 {overlap}개 있습니다."

    def train(self, rep, n):
        """반복 rep 의 학습 풀에서 앞 n 개 (Sobol 접두어라서 0.5N 데이터는 N, 2N 데이터에 포함됨)."""
        assert n <= C.MAX_TRAIN, f"학습 데이터 {n}개 > 상한 {C.MAX_TRAIN}"
        d = self.pool[self.pool["rep"] == rep].sort_values("order").head(n)
        assert len(d) == n, f"rep {rep}: 유효 행이 {len(d)}개뿐이라 n={n}을 만들 수 없습니다."
        return d[C.TANK_COLS].to_numpy(float), d[C.OUTPUT_COLS].to_numpy(float)

    def test(self, k):
        t = self.tests[k]
        return t[C.TANK_COLS].to_numpy(float), t[C.OUTPUT_COLS].to_numpy(float)


# ------------------------------------------------------------------ 지표
def load_limits():
    """limits.private.json (선택). 형식은 limits.example.json 참고: {"출력명": [하한 또는 null, 상한 또는 null]}"""
    if not C.LIMITS_FILE.exists():
        return None
    raw = json.loads(C.LIMITS_FILE.read_text(encoding="utf-8"))
    return {k: v for k, v in raw.items() if k in ["shearforce", "bendingmoment", "propellerimmersion"]}


def feasible(y, lim):
    ok = np.ones(len(y), bool)
    for col, (lo, hi) in lim.items():
        j = C.OUTPUT_COLS.index(col)
        if lo is not None:
            ok &= y[:, j] >= lo
        if hi is not None:
            ok &= y[:, j] <= hi
    return ok


def score(y, p, prefix, limits=None):
    """가이드라인 2.1 성공률(동시·변수별) + 출력별 MAE/RMSE/최대오차."""
    err = np.abs(p - y)
    ok_var = err[:, ATT_IDX] <= TOL
    r = {f"{prefix}_success": ok_var.all(1).mean()}
    for k, c in enumerate(C.ATTITUDE_COLS):
        r[f"{prefix}_success_{c}"] = ok_var[:, k].mean()
    for j, c in enumerate(C.OUTPUT_COLS):
        r[f"{prefix}_mae_{c}"] = err[:, j].mean()
        r[f"{prefix}_rmse_{c}"] = np.sqrt((err[:, j] ** 2).mean())
        r[f"{prefix}_maxerr_{c}"] = err[:, j].max()
    r[f"{prefix}_nrmse_mean"] = float((np.sqrt((err ** 2).mean(0)) / y.std(0)).mean())
    if limits:   # 참고 지표: feasibility 판정 일치율 (B 성공 판정에는 포함하지 않음)
        r[f"{prefix}_feas_agree"] = (feasible(p, limits) == feasible(y, limits)).mean()
    return r


def time_inference(model, X, n_single=200, repeats=3):
    """단건: 1행 predict 평균 ms. 일괄: 1,000행 predict 1회 ms (repeats 중 최솟값)."""
    Xb = X[:1000] if len(X) >= 1000 else np.resize(X, (1000, X.shape[1]))
    model.predict(Xb[:10])  # warm-up
    best = np.inf
    for _ in range(repeats):
        t = time.perf_counter(); model.predict(Xb); best = min(best, time.perf_counter() - t)
    t = time.perf_counter()
    for i in range(n_single):
        model.predict(X[i % len(X):i % len(X) + 1])
    return (time.perf_counter() - t) / n_single * 1000, best * 1000


def model_kb(model):
    buf = io.BytesIO()
    joblib.dump(model, buf, compress=0)
    return buf.tell() / 1024


# ------------------------------------------------------------------ 실행·기록
KEY = ["tag", "dataset", "model", "n", "seed"]


class Recorder:
    """results/<tag>/runs.csv 에 1행씩 즉시 추가. 이미 있는 (모델, n, seed) 는 건너뛰어 중단 후 재개 가능."""

    def __init__(self, tag):
        self.dir = C.RESULTS_DIR / tag
        self.dir.mkdir(parents=True, exist_ok=True)
        self.path = self.dir / "runs.csv"
        self.tag = tag
        self.done = set()
        if self.path.exists():
            d = pd.read_csv(self.path)
            self.done = set(zip(d["model"], d["n"], d["seed"]))

    def has(self, model, n, seed):
        return (model, n, seed) in self.done

    def add(self, row):
        pd.DataFrame([row]).to_csv(self.path, mode="a", header=not self.path.exists(), index=False)
        self.done.add((row["model"], row["n"], row["seed"]))


def run_one(rec, data, model_name, n, seed, data_rep, n_jobs=-1, save_pred=True, limits=None):
    X, y = data.train(data_rep, n)
    model = M.build(model_name, seed, n_jobs=n_jobs)
    t = time.perf_counter()
    model.fit(X, y)
    fit_s = time.perf_counter() - t

    row = {"tag": rec.tag, "dataset": data.train_name, "model": model_name, "n": n, "seed": seed,
           "data_rep": data_rep, "fit_s": fit_s, "time": datetime.now().isoformat(timespec="seconds")}
    # 학습 데이터 자체에 대한 오차 (과적합/과소적합 진단용: train vs test 차이)
    row.update(score(y, model.predict(X), "train"))
    for k in data.tests:
        Xt, yt = data.test(k)
        p = model.predict(Xt)
        row.update(score(yt, p, k, limits))
        if save_pred:
            pd_dir = rec.dir / "preds" / model_name
            pd_dir.mkdir(parents=True, exist_ok=True)
            np.save(pd_dir / f"{k}_n{n}_s{seed:02d}.npy", p.astype(np.float32))
    row["single_ms"], row["batch1k_ms"] = time_inference(model, data.test("test")[0])
    row["model_kb"] = model_kb(model)
    row["n_params"], row["n_trees"] = M.complexity(model)   # 표현력(복잡도) 비교용
    rec.add(row)
    msg = f"  {model_name:9s} n={n:5d} seed={seed:2d}  success={row['test_success']*100:5.1f}%  " \
          f"(D {row['test_success_draft']*100:5.1f} / T {row['test_success_trim']*100:5.1f} / " \
          f"H {row['test_success_heel']*100:5.1f})  fit {fit_s:6.1f}s  1-shot {row['single_ms']:.3f}ms"
    if "ops_success" in row:
        msg += f"  ops {row['ops_success']*100:5.1f}%"
    print(msg, flush=True)
    return row


def parse_seeds(s, default_n):
    """'0-29' | '0,1,5' | None -> 리스트"""
    if s is None:
        return list(range(default_n))
    out = []
    for part in str(s).split(","):
        a, _, b = part.partition("-")
        out += list(range(int(a), int(b) + 1)) if b else [int(a)]
    return out
