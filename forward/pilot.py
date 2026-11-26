"""예비실험 (가이드라인 2.2): Random 샘플링 + LightGBM 으로 샘플 수별 성공률을 재고 예산 N 을 정한다.

    python -m forward.pilot                          # pilot_random, 기본 격자, 10 반복
    python -m forward.pilot --grid 1500 2500 3000    # 구간을 좁혀 추가 측정 (기존 결과에 이어 붙음)
    python -m forward.pilot --dataset train_sobol --seeds 0-9   # 참고: 같은 조건을 Sobol 데이터로

결과: results/pilot_random/  (다른 데이터셋이면 results/pilot_<dataset>/)
    runs.csv                 (n, seed) 별 지표
    pilot_summary.csv        n 별 성공률 평균·표준편차
    fig_pilot_success_vs_n.png
    budget.json              선택된 N 과 본실험 예산 [0.5N, N, 2N]  (pilot_random 일 때만)

N 선택 규칙: 2N <= 10,000 을 만족하는 측정 지점 중 평균 성공률이 70~80% 안에 들고 75%에 가장 가까운 n.
            구간 안에 드는 n 이 없으면 구간에 가장 가까운 n 을 고르고 in_target=false 로 표시한다.
"""
import argparse
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from common import config as C
from forward import core
from forward.models import BASELINE


def choose_budget(summary):
    lo, hi = C.TARGET_SUCCESS
    cand = summary[summary["n"] * 2 <= C.MAX_TRAIN].copy()
    cand["gap"] = np.maximum(lo - cand["mean"], 0) + np.maximum(cand["mean"] - hi, 0)
    cand["to_mid"] = (cand["mean"] - (lo + hi) / 2).abs()
    best = cand.sort_values(["gap", "to_mid"]).iloc[0]
    return int(best["n"]), bool(best["gap"] == 0), float(best["mean"])


def interpolate(summary, target):
    """log(n) 에 대해 선형 보간한 성공률 target 도달 n (단조 증가 구간에서만)."""
    s = summary.sort_values("n")
    for (n0, m0), (n1, m1) in zip(s[["n", "mean"]].values[:-1], s[["n", "mean"]].values[1:]):
        if m0 <= target <= m1 and m1 > m0:
            return float(np.exp(np.log(n0) + (target - m0) / (m1 - m0) * (np.log(n1) - np.log(n0))))
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="pilot_random")
    ap.add_argument("--grid", nargs="*", type=int, default=C.PILOT_GRID)
    ap.add_argument("--seeds", default=None, help="예: 0-9 (기본: 데이터셋의 모든 반복)")
    ap.add_argument("--n-jobs", type=int, default=-1)
    a = ap.parse_args()

    data = core.Data(a.dataset)
    rec = core.Recorder(a.dataset if a.dataset.startswith("pilot") else f"pilot_{a.dataset}")
    seeds = core.parse_seeds(a.seeds, len(data.reps))
    limits = core.load_limits()
    print(f"[예비실험] {a.dataset} + {BASELINE}  grid={a.grid}  seeds={seeds[0]}..{seeds[-1]}")
    for n in sorted(a.grid):
        for s in seeds:
            if not rec.has(BASELINE, n, s):
                core.run_one(rec, data, BASELINE, n, s, data_rep=s, n_jobs=a.n_jobs,
                             save_pred=False, limits=limits)

    runs = pd.read_csv(rec.path)
    runs = runs[runs["model"] == BASELINE]
    g = runs.groupby("n")
    summary = pd.DataFrame({"mean": g["test_success"].mean(), "std": g["test_success"].std(),
                            "reps": g.size(),
                            **{f"{c}_mean": g[f"test_success_{c}"].mean() for c in C.ATTITUDE_COLS}}).reset_index()
    summary.to_csv(rec.dir / "pilot_summary.csv", index=False)
    print("\n" + (summary.set_index("n")[["mean", "std", "reps"] + [f"{c}_mean" for c in C.ATTITUDE_COLS]]
                  .assign(**{"mean": lambda d: d["mean"] * 100, "std": lambda d: d["std"] * 100}).round(2).to_string()))

    N, in_target, m = choose_budget(summary)
    interp = interpolate(summary, sum(C.TARGET_SUCCESS) / 2)
    budgets = [int(round(N * k)) for k in C.BUDGET_MULTIPLIERS]
    print(f"\n선택 N = {N}  (평균 성공률 {m*100:.1f}%, 목표 구간 {'안' if in_target else '밖'})  -> 본실험 예산 {budgets}")
    if interp:
        print(f"참고: 75% 도달 보간값 ≈ {interp:.0f}. 이 값을 쓰려면 --grid {int(round(interp, -2))} 로 확인 후 run.py --N 지정")
    if not in_target:
        print("[주의] 2N <= 10,000 안에서 70~80% 에 드는 n 이 없습니다. 논문 실험 설계에 이 사실과 선택한 N 을 명시하세요.")

    # 그림: 샘플 수 대비 성공률 (반복 표준편차 음영, 목표 구간 표시)
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    ax.axhspan(C.TARGET_SUCCESS[0] * 100, C.TARGET_SUCCESS[1] * 100, color="#eda100", alpha=0.15, lw=0,
               label="target 70-80%")
    s = summary.sort_values("n")
    ax.plot(s["n"], s["mean"] * 100, "-o", color="#2a78d6", lw=2, ms=6, label=f"{BASELINE} (all 3 within tol)")
    ax.fill_between(s["n"], (s["mean"] - s["std"]) * 100, (s["mean"] + s["std"]) * 100, color="#2a78d6", alpha=0.18, lw=0)
    for c, col in zip(C.ATTITUDE_COLS, ["#1baf7a", "#eb6834", "#6250d6"]):
        ax.plot(s["n"], s[f"{c}_mean"] * 100, "--", color=col, lw=1.2, label=f"{c} only")
    ax.axvline(N, color="#52514e", lw=1, ls=":")
    ax.annotate(f"N={N}", (N, 3), fontsize=8, color="#52514e", ha="left")
    ax.set_xscale("log"); ax.set_ylim(0, 102)
    ax.set_xlabel("training samples n (log)"); ax.set_ylabel("test success rate (%)")
    ax.set_title(f"Pilot: {a.dataset} + {BASELINE} ({int(s['reps'].min())} reps, mean ± std)", fontsize=10)
    ax.grid(alpha=0.25); ax.legend(fontsize=7, loc="lower right", frameon=False)
    for sp in ["top", "right"]:
        ax.spines[sp].set_visible(False)
    fig.tight_layout(); fig.savefig(rec.dir / "fig_pilot_success_vs_n.png", dpi=200); plt.close(fig)

    if a.dataset == "pilot_random":
        out = {"N": N, "budgets": budgets, "in_target": in_target, "pilot_mean_success_at_N": m,
               "interpolated_n_for_75pct": interp, "rule": __doc__.split("N 선택 규칙:")[1].strip()}
        (C.RESULTS_DIR / "budget.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"저장: results/budget.json")
    print(f"저장: {rec.dir.relative_to(C.ROOT)}/")


if __name__ == "__main__":
    main()
