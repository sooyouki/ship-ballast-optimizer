"""본실험 결과 -> 논문용 그림(PNG)과 표. 재학습 없이 results/<tag>/runs.csv, preds/ 만 읽는다.

    python -m forward.figures                 # tag=main
    python -m forward.figures --seed 3        # 산점도에 쓸 대표 시드 변경

가이드라인 3.2 필수 그림
    fig_parity_n<n>.png          모델별 Toy LC 대비 예측 산점도 (Trim, Heel, Draft) + 허용 오차 띠
    fig_success_box.png          모델별 성공률 박스플롯 (시드 반복), 예산 0.5N/N/2N 묶음
    fig_time_vs_rmse.png         단건 추론 시간(가로) 대비 RMSE(세로) trade-off
추가 그림
    fig_success_vs_budget.png    예산에 따른 성공률 (평균 ± 표준편차 음영)
    fig_success_by_var_n<N>.png  변수별 성공률 (어떤 변수가 동시 성공률을 떨어뜨리는지)
    fig_ops_vs_test.png          (ops_test 가 있을 때) 균등 테스트 vs 운항 조건 테스트 성공률
    fig_fit_diagnosis.png        (train_* 기록이 있을 때) 학습 vs 테스트 RMSE: 과적합/과소적합 진단
    fig_complexity.png           (n_params 기록이 있을 때) 파라미터 수 대비 학습/테스트 성공률: 표현력 비교
표
    summary.csv                  모델 x n 별 평균·표준편차 (성공률, MAE/RMSE/최대오차, 시간, 크기)
    table_n<n>.md                논문 표 초안 (평균 ± 표준편차)
"""
import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FormatStrFormatter, NullFormatter
import numpy as np
import pandas as pd

from common import config as C
from common.io import load_dataset
from forward.models import ALL_MODELS

PALETTE = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948", "#52514e"]
COLOR = dict(zip(ALL_MODELS, PALETTE))          # 모델 -> 색 고정 (모델 수가 바뀌어도 색 유지)
INK, MUTED = "#0b0b0b", "#52514e"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.titlesize": 10})


def clean(ax):
    for sp in ["top", "right"]:
        ax.spines[sp].set_visible(False)
    ax.grid(alpha=0.25, lw=0.6)


def md_table(t):
    """pandas.to_markdown 은 tabulate 가 필요해서 직접 작성."""
    cols = [t.index.name or "model"] + list(t.columns)
    rows = [[str(i)] + [str(v) for v in r] for i, r in zip(t.index, t.values)]
    return "\n".join(["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
                     + ["| " + " | ".join(r) + " |" for r in rows])


def budget_labels(ns):
    ns = sorted(ns)
    if len(ns) == 3:
        return {ns[0]: f"0.5N={ns[0]}", ns[1]: f"N={ns[1]}", ns[2]: f"2N={ns[2]}"}
    return {n: f"n={n}" for n in ns}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="main")
    ap.add_argument("--seed", type=int, default=0, help="산점도에 쓸 대표 시드")
    a = ap.parse_args()
    d = C.RESULTS_DIR / a.tag
    runs = pd.read_csv(d / "runs.csv").drop_duplicates(["model", "n", "seed"], keep="last")
    models = [m for m in ALL_MODELS if m in runs["model"].unique()]
    ns = sorted(runs["n"].unique())
    lab = budget_labels(ns)
    N = ns[len(ns) // 2]
    has_ops = "ops_success" in runs

    # ---------------- 표 ----------------
    metric_cols = [c for c in runs.columns if c.startswith(("test_", "ops_", "train_"))] + \
                  [c for c in ["fit_s", "single_ms", "batch1k_ms", "model_kb", "n_params", "n_trees"] if c in runs]
    g = runs.groupby(["model", "n"])[metric_cols]
    summary = g.mean().add_suffix("_mean").join(g.std().add_suffix("_std")).join(g.size().rename("reps"))
    summary = summary.reindex(pd.MultiIndex.from_product([models, ns], names=["model", "n"])).dropna(how="all")
    summary.to_csv(d / "summary.csv")
    for n in ns:
        s = summary.xs(n, level="n")
        pm = lambda c, k=100, f=".1f": (s[f"{c}_mean"] * k).map(f"{{:{f}}}".format) + " ± " + (s[f"{c}_std"] * k).map(f"{{:{f}}}".format)
        t = pd.DataFrame({"success (%)": pm("test_success"),
                          **{f"{c} (%)": pm(f"test_success_{c}") for c in C.ATTITUDE_COLS},
                          **{f"RMSE {c}": pm(f"test_rmse_{c}", 1, ".4f") for c in C.ATTITUDE_COLS},
                          **{f"MaxErr {c}": pm(f"test_maxerr_{c}", 1, ".3f") for c in C.ATTITUDE_COLS},
                          "1-shot (ms)": pm("single_ms", 1, ".3f"), "1k batch (ms)": pm("batch1k_ms", 1, ".2f"),
                          "size (KB)": s["model_kb_mean"].map("{:.0f}".format), "reps": s["reps"].astype(int)})
        if "n_params_mean" in s:
            t.insert(len(t.columns) - 1, "params", s["n_params_mean"].map(lambda v: f"{v:,.0f}" if np.isfinite(v) else "-"))
        if "train_success_mean" in s:
            t.insert(1, "train success (%)", pm("train_success"))
        if has_ops:
            t.insert(1, "ops success (%)", pm("ops_success"))
        (d / f"table_n{n}.md").write_text(f"# {lab[n]} (test {C.TEST_SIZE}, mean ± std over seeds)\n\n"
                                          + md_table(t) + "\n", encoding="utf-8")
    print((summary["test_success_mean"].unstack("n") * 100).round(1).rename(columns=lab).to_string())

    # ---------------- 1) parity: Trim, Heel, Draft ----------------
    test = load_dataset("test_random")
    order = ["trim", "heel", "draft"]
    for n in ns:
        avail = [m for m in models if (d / "preds" / m / f"test_n{n}_s{a.seed:02d}.npy").exists()]
        if not avail:
            continue
        fig, axes = plt.subplots(len(avail), 3, figsize=(9.5, 2.9 * len(avail)), squeeze=False)
        for i, m in enumerate(avail):
            p = np.load(d / "preds" / m / f"test_n{n}_s{a.seed:02d}.npy")
            for k, c in enumerate(order):
                ax, j = axes[i, k], C.OUTPUT_COLS.index(c)
                yt, tol = test[c].to_numpy(), C.SUCCESS_TOL[c]
                ax.scatter(yt, p[:, j], s=3, alpha=0.35, color=COLOR[m], lw=0)
                xs = np.array([yt.min(), yt.max()])
                ax.plot(xs, xs, color=INK, lw=0.8)
                ax.plot(xs, xs + tol, color=MUTED, lw=0.7, ls="--"); ax.plot(xs, xs - tol, color=MUTED, lw=0.7, ls="--")
                within = (np.abs(p[:, j] - yt) <= tol).mean() * 100
                ax.set_title(f"{m} | {c}  (±{tol}: {within:.1f}%)")
                ax.set_xlabel(f"Toy LC {c}"); ax.set_ylabel("predicted"); clean(ax)
        fig.suptitle(f"Predicted vs Toy LC ({lab[n]}, seed {a.seed})", y=1.0)
        fig.tight_layout(); fig.savefig(d / f"fig_parity_n{n}.png", dpi=200, bbox_inches="tight"); plt.close(fig)

    # ---------------- 2) success boxplot grouped by budget ----------------
    fig, ax = plt.subplots(figsize=(max(7, 1.1 * len(models) * len(ns)), 4.4))
    w = 0.8 / len(models)
    for k, m in enumerate(models):
        vals = [runs[(runs.model == m) & (runs.n == n)]["test_success"].to_numpy() * 100 for n in ns]
        pos = np.arange(len(ns)) + (k - (len(models) - 1) / 2) * w
        bp = ax.boxplot(vals, positions=pos, widths=w * 0.85, patch_artist=True, showfliers=True,
                        medianprops=dict(color=INK, lw=1.2), flierprops=dict(ms=3, mec=COLOR[m]),
                        whiskerprops=dict(color=MUTED), capprops=dict(color=MUTED))
        for b in bp["boxes"]:
            b.set(facecolor=COLOR[m], alpha=0.75, edgecolor="white", lw=1)
        ax.plot([], [], "s", color=COLOR[m], label=m)
    ax.axhspan(C.TARGET_SUCCESS[0] * 100, C.TARGET_SUCCESS[1] * 100, color="#eda100", alpha=0.10, lw=0)
    ax.set_xticks(range(len(ns)), [lab[n] for n in ns])
    ax.set_ylabel("test success rate (%) : Draft, Trim, Heel all within tol")
    ax.set_title(f"Success rate over {runs.groupby(['model','n']).size().min()} seeds (band: baseline target 70-80%)")
    ax.legend(ncol=min(len(models), 8), fontsize=8, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.1))
    clean(ax); fig.tight_layout(); fig.savefig(d / "fig_success_box.png", dpi=200, bbox_inches="tight"); plt.close(fig)

    # ---------------- 3) inference time vs RMSE ----------------
    marks = dict(zip(ns, ["o", "s", "^", "D", "v"]))
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2))
    for ax, c in zip(axes, C.ATTITUDE_COLS):
        for m in models:
            s = summary.loc[m]
            ax.plot(s["single_ms_mean"], s[f"test_rmse_{c}_mean"], color=COLOR[m], lw=1, alpha=0.6)
            for n in s.index:
                ax.errorbar(s.loc[n, "single_ms_mean"], s.loc[n, f"test_rmse_{c}_mean"],
                            yerr=s.loc[n, f"test_rmse_{c}_std"], fmt=marks[n], color=COLOR[m], ms=6,
                            mec="white", mew=1, elinewidth=0.8, capsize=2)
            ax.annotate(m, (s["single_ms_mean"].iloc[-1], s[f"test_rmse_{c}_mean"].iloc[-1]),
                        xytext=(4, 0), textcoords="offset points", fontsize=7, color=MUTED)
        ax.axhline(C.SUCCESS_TOL[c], color=MUTED, ls="--", lw=0.7)
        ax.set_xscale("log"); ax.set_yscale("log")
        for axis in (ax.xaxis, ax.yaxis):
            axis.set_major_formatter(FormatStrFormatter("%g")); axis.set_minor_formatter(NullFormatter())
        ax.set_xlabel("single-sample inference time (ms, log)"); ax.set_ylabel(f"RMSE {c}")
        ax.set_title(f"{c}  (dashed: tolerance ±{C.SUCCESS_TOL[c]})"); clean(ax)
    for n in ns:
        axes[0].plot([], [], marks[n], color=MUTED, label=lab[n])
    axes[0].legend(fontsize=7, frameon=False)
    fig.tight_layout(); fig.savefig(d / "fig_time_vs_rmse.png", dpi=200); plt.close(fig)

    # ---------------- 4) success vs budget ----------------
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    for m in models:
        s = summary.loc[m]
        mu, sd = s["test_success_mean"] * 100, s["test_success_std"] * 100
        ax.plot(s.index, mu, "-o", color=COLOR[m], lw=2, ms=6, mec="white", label=m)
        ax.fill_between(s.index, mu - sd, mu + sd, color=COLOR[m], alpha=0.15, lw=0)
    ax.set_xscale("log"); ax.set_xticks(ns, [lab[n] for n in ns]); ax.minorticks_off()
    ax.set_xlabel("training samples"); ax.set_ylabel("test success rate (%)")
    ax.set_title("Success rate vs budget (mean ± std over seeds)")
    ax.legend(fontsize=7, frameon=False); clean(ax)
    fig.tight_layout(); fig.savefig(d / "fig_success_vs_budget.png", dpi=200); plt.close(fig)

    # ---------------- 4b) fit diagnosis: train vs test (train_* 열이 있을 때) ----------------
    if "train_success" in runs:
        fig, axes = plt.subplots(1, 3, figsize=(13, 4.2))
        for ax, c in zip(axes, C.ATTITUDE_COLS):
            for m in models:
                s = summary.loc[m]
                if f"train_rmse_{c}_mean" not in s or s[f"train_rmse_{c}_mean"].isna().all():
                    continue
                ax.plot(s.index, s[f"test_rmse_{c}_mean"], "-o", color=COLOR[m], lw=2, ms=5, mec="white", label=m)
                ax.plot(s.index, s[f"train_rmse_{c}_mean"], "--", color=COLOR[m], lw=1.2, marker="o", ms=4,
                        mfc="white")
            ax.axhline(C.SUCCESS_TOL[c], color=MUTED, ls=":", lw=0.8)
            ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xticks(ns, [lab[n] for n in ns]); ax.minorticks_off()
            ax.yaxis.set_major_formatter(FormatStrFormatter("%g"))
            ax.set_ylabel(f"RMSE {c}"); ax.set_title(f"{c}: test (solid) vs train (dashed)"); clean(ax)
        axes[0].legend(fontsize=7, frameon=False)
        fig.suptitle("Fit diagnosis (large train-test gap = overfitting, both high and flat = underfitting)", y=1.02)
        fig.tight_layout(); fig.savefig(d / "fig_fit_diagnosis.png", dpi=200, bbox_inches="tight"); plt.close(fig)

    # ---------------- 4c) complexity vs fit (n_params, train_* 가 있을 때) ----------------
    if "n_params" in runs and "train_success" in runs:
        fig, axes = plt.subplots(1, len(ns), figsize=(4.6 * len(ns), 4.4), sharey=True, squeeze=False)
        for ax, n in zip(axes[0], ns):
            s_ = summary.xs(n, level="n")
            for m in s_.index:
                x = s_.loc[m, "n_params_mean"]
                if not np.isfinite(x):
                    continue
                tr, te = s_.loc[m, "train_success_mean"] * 100, s_.loc[m, "test_success_mean"] * 100
                ax.plot([x, x], [te, tr], color=COLOR[m], lw=1.5, alpha=0.7)
                ax.plot(x, tr, "o", ms=8, mfc="white", mec=COLOR[m], mew=1.8)
                ax.plot(x, te, "o", ms=8, color=COLOR[m], mec="white", mew=1, label=m)
                ax.annotate(m, (x, te), xytext=(5, -10), textcoords="offset points", fontsize=7, color=MUTED)
            ax.set_xscale("log"); ax.set_xlabel("free parameters (log)"); ax.set_title(lab[n]); clean(ax)
        axes[0, 0].set_ylabel("success rate (%)  filled=test, hollow=train")
        h, l = axes[0, -1].get_legend_handles_labels()
        fig.legend(h, l, fontsize=8, frameon=False, loc="lower center", ncol=len(l), bbox_to_anchor=(0.5, -0.08))
        fig.suptitle("Model complexity vs fit (long bar = overfitting, both low = underfitting)", y=1.02)
        fig.tight_layout(); fig.savefig(d / "fig_complexity.png", dpi=200, bbox_inches="tight"); plt.close(fig)

    # ---------------- 5) per-variable success at N ----------------
    s = summary.xs(N, level="n")
    cats = ["success"] + [f"success_{c}" for c in C.ATTITUDE_COLS]
    names = ["all 3 (simultaneous)"] + C.ATTITUDE_COLS
    fig, ax = plt.subplots(figsize=(8, 4))
    w = 0.8 / len(s)
    for k, m in enumerate(s.index):
        x = np.arange(len(cats)) + (k - (len(s) - 1) / 2) * w
        ax.bar(x, [s.loc[m, f"test_{c}_mean"] * 100 for c in cats], w * 0.9,
               yerr=[s.loc[m, f"test_{c}_std"] * 100 for c in cats], color=COLOR[m], label=m,
               error_kw=dict(lw=0.8, ecolor=MUTED, capsize=2))
    ax.set_xticks(range(len(cats)), names); ax.set_ylim(0, 105); ax.set_ylabel("test success rate (%)")
    ax.set_title(f"Success rate by variable ({lab[N]})")
    ax.legend(fontsize=7, frameon=False, ncol=4); clean(ax)
    fig.tight_layout(); fig.savefig(d / f"fig_success_by_var_n{N}.png", dpi=200); plt.close(fig)

    # ---------------- 6) uniform test vs operating-condition test ----------------
    if has_ops:
        fig, ax = plt.subplots(figsize=(7, 3.8))
        x = np.arange(len(s))
        ax.bar(x - 0.2, s["test_success_mean"] * 100, 0.38, yerr=s["test_success_std"] * 100,
               color=[COLOR[m] for m in s.index], error_kw=dict(lw=0.8, ecolor=MUTED), label="uniform test")
        ax.bar(x + 0.2, s["ops_success_mean"] * 100, 0.38, yerr=s["ops_success_std"] * 100,
               color=[COLOR[m] for m in s.index], alpha=0.45, hatch="//", edgecolor="white",
               error_kw=dict(lw=0.8, ecolor=MUTED), label="operating-condition test")
        ax.set_xticks(x, s.index); ax.set_ylabel("success rate (%)"); ax.set_ylim(0, 105)
        ax.set_title(f"Distribution shift, {lab[N]} (solid: uniform test, hatched: operating conditions)")
        ax.legend(fontsize=7, frameon=False); clean(ax)
        fig.tight_layout(); fig.savefig(d / "fig_ops_vs_test.png", dpi=200); plt.close(fig)

    print(f"\n저장: {d.relative_to(C.ROOT)}/  (summary.csv, table_n*.md, fig_*.png)")


if __name__ == "__main__":
    main()
