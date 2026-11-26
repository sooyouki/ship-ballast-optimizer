"""(선택) 분포 이동 테스트셋: 기존 100k '운항 조건' 데이터에서 조건별 1,000개씩 뽑아 datasets/ops_test.csv 생성.

기존 100k 는 FLD/FLA/BLD/BLA/PRT 다섯 운항 조건에 몰려 있는(화물·작은 탱크가 조건별 수준에 묶인) 데이터라
균등 59차원 공간에서 학습한 모델이 '실제 운항에 가까운 입력'에서 얼마나 유지되는지 보는 데 쓴다
(가이드라인 3.2 제안서 질문 3). 학습·튜닝에는 절대 쓰지 않는다. Toy LC 재실행은 필요 없다.

    python -m sampling.make_ops_testset \
        --input  <예전 폴더>/sampling/inputs/doe_100k.csv \
        --output <예전 폴더>/sampling/results/doe_100k_calculated.csv
"""
import argparse
import json

import numpy as np
import pandas as pd

from common import config as C
from common.io import md5, read_csv


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--per-condition", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=C.pool_seed("test", 1))
    a = ap.parse_args()

    x, y = read_csv(a.input), read_csv(a.output)
    df = x[[C.ID_COL] + C.TANK_COLS].merge(y[[C.ID_COL] + C.OUTPUT_COLS], on=C.ID_COL)
    df = df[np.isfinite(df[C.TANK_COLS + C.OUTPUT_COLS].to_numpy(float)).all(1)]
    df["condition"] = df[C.ID_COL].str.split("_").str[0]
    rng = np.random.default_rng(a.seed)
    keep = np.concatenate([rng.choice(idx, min(a.per_condition, len(idx)), replace=False)
                           for _, idx in sorted(df.groupby("condition").groups.items())])
    df = df.loc[np.sort(keep)].reset_index(drop=True)
    df.insert(1, "design", "ops")
    df.insert(2, "rep", 0)
    df.insert(3, "order", np.arange(len(df)))

    C.DATASET_DIR.mkdir(parents=True, exist_ok=True)
    out = C.DATASET_DIR / f"{C.OPS_TEST}.csv"
    df.to_csv(out, index=False)
    (C.DATASET_DIR / f"{C.OPS_TEST}_build.json").write_text(json.dumps({
        "src_input": str(a.input), "src_input_md5": md5(a.input),
        "src_output": str(a.output), "src_output_md5": md5(a.output),
        "seed": a.seed, "rows": len(df), "condition_counts": df["condition"].value_counts().to_dict(),
        "md5": md5(out)}, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"{out.relative_to(C.ROOT)}: {len(df):,}행  {df['condition'].value_counts().to_dict()}")


if __name__ == "__main__":
    main()
