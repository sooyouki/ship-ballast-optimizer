"""본실험 (가이드라인 2.2-4, 2.3): 예산 0.5N, N, 2N x 모델 x 시드 30회. 중단해도 다시 실행하면 이어서 함.

    python -m forward.run                                 # budget.json 의 N, 기본 모델, 시드 0-29
    python -m forward.run --models lightgbm ridge lasso   # 일부 모델만
    python -m forward.run --seeds 0-4                     # 빠른 점검용
    python -m forward.run --N 2000                        # N 직접 지정
    python -m forward.run --fixed-data                    # 모든 시드가 같은 학습 풀(반복 0)을 사용 (아래 참고)

데이터 규칙
- 시드 s 의 학습 데이터 = train_sobol 반복 s 의 앞 n 개 (반복마다 scramble 이 다른 독립 Sobol 설계).
  같은 시드 안에서는 모든 모델이 똑같은 학습 데이터를 쓴다 (가이드라인 2.2).
- --fixed-data: 학습 풀을 반복 0 하나(10,000개)로 고정하고 시드는 모델 난수에만 쓴다.
  '생성한 학습 데이터 총량도 10,000개 이하'로 해석해야 할 때 사용. 이 경우 Ridge/Lasso 처럼
  결정적인 모델은 반복 간 분산이 0 이 된다.
- 테스트셋(test_random, 선택: ops_test)은 학습·튜닝에 쓰지 않음.

결과: results/<tag>/runs.csv (1행 = 모델 x n x 시드), preds/<model>/*.npy, run_config.json
그림·표: python -m forward.figures --tag <tag>
"""
import argparse
import json
import platform
from datetime import datetime

from common import config as C
from forward import core
from forward import models as M


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--N", type=int, default=None, help="기본: results/budget.json")
    ap.add_argument("--budgets", nargs="*", type=int, default=None, help="예산을 직접 지정 (기본 0.5N, N, 2N)")
    ap.add_argument("--models", nargs="*", default=M.DEFAULT_MODELS, choices=M.ALL_MODELS)
    ap.add_argument("--seeds", default=None, help=f"예: 0-29 (기본 0-{C.N_SEEDS - 1})")
    ap.add_argument("--dataset", default="train_sobol")
    ap.add_argument("--fixed-data", action="store_true")
    ap.add_argument("--tag", default="main")
    ap.add_argument("--n-jobs", type=int, default=-1)
    a = ap.parse_args()

    if a.budgets:
        budgets = sorted(a.budgets)
    else:
        if a.N is None:
            bj = C.RESULTS_DIR / "budget.json"
            if not bj.exists():
                raise SystemExit("results/budget.json 이 없습니다. 먼저 python -m forward.pilot 을 실행하거나 --N 을 주세요.")
            a.N = json.loads(bj.read_text())["N"]
        budgets = [int(round(a.N * k)) for k in C.BUDGET_MULTIPLIERS]
    if max(budgets) > C.MAX_TRAIN:
        raise SystemExit(f"최대 예산 {max(budgets)} > 학습 데이터 상한 {C.MAX_TRAIN}. N 을 {C.MAX_TRAIN // 2} 이하로.")

    data = core.Data(a.dataset)
    seeds = core.parse_seeds(a.seeds, C.N_SEEDS)
    if not a.fixed_data:
        missing = [s for s in seeds if s not in data.reps]
        if missing:
            raise SystemExit(f"{a.dataset} 에 반복 {missing} 이 없습니다 (있는 반복: {data.reps[0]}..{data.reps[-1]}).")
    rec = core.Recorder(a.tag)
    limits = core.load_limits()

    cfg_path = rec.dir / "run_config.json"
    cfg = json.loads(cfg_path.read_text()) if cfg_path.exists() else {}
    cfg.update(updated=datetime.now().isoformat(timespec="seconds"), dataset=a.dataset, budgets=budgets,
               N=a.N, fixed_data=a.fixed_data, models=sorted(set(cfg.get("models", [])) | set(a.models)),
               success_tol=C.SUCCESS_TOL, inner_val_frac=C.INNER_VAL_FRAC, tests=list(data.tests),
               hyperparameters=M.describe(), machine=platform.platform(), python=platform.python_version())
    cfg_path.write_text(json.dumps(cfg, ensure_ascii=False, indent=2, default=str), encoding="utf-8")

    todo = [(n, s, m) for n in budgets for s in seeds for m in a.models if not rec.has(m, n, s)]
    print(f"[본실험] {a.dataset}  budgets={budgets}  models={a.models}  seeds={seeds[0]}..{seeds[-1]}"
          f"  남은 실행 {len(todo)}개 (완료 {len(budgets) * len(seeds) * len(a.models) - len(todo)}개)")
    for n, s, m in todo:
        core.run_one(rec, data, m, n, s, data_rep=0 if a.fixed_data else s, n_jobs=a.n_jobs, limits=limits)
    print(f"\n완료. 그림·표: python -m forward.figures --tag {a.tag}")


if __name__ == "__main__":
    main()
