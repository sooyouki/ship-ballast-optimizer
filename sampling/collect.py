"""2단계: Toy LC 결과 병합 -> sampling/datasets/<name>.csv

    python -m sampling.collect               # 결과가 준비된 데이터셋 전부
    python -m sampling.collect --only test_random

toylc_inputs/<파일>.csv 마다 toylc_outputs/<파일>_calculated.csv 가 있어야 함.
출력 컬럼: scenario_id, design, rep, order, 1..59, draft, trim, heel, shearforce, bendingmoment, propellerimmersion
계산 실패(NaN/inf) 행은 제거하고 개수를 <name>_build.json 에 기록.
"""
import argparse
import json
from datetime import datetime

import numpy as np
import pandas as pd

from common import config as C
from common.io import md5, read_csv


def collect(name):
    design = C.DATASETS[name][0]
    inputs = sorted(p for p in C.TOYLC_IN_DIR.glob(f"{name}*.csv"))
    if not inputs:
        print(f"[건너뜀] {name}: 입력 CSV 없음 (make_inputs 먼저)")
        return None
    outs = [C.TOYLC_OUT_DIR / f"{p.stem}_calculated.csv" for p in inputs]
    missing = [o.name for o in outs if not o.exists()]
    if missing:
        print(f"[건너뜀] {name}: Toy LC 결과 없음 -> {missing}")
        return None

    parts, log = [], {"files": {}}
    for pi, po in zip(inputs, outs):
        x, y = read_csv(pi), read_csv(po)
        assert not y[C.ID_COL].duplicated().any(), f"{po.name}: scenario_id 중복"
        only_x = len(set(x[C.ID_COL]) - set(y[C.ID_COL]))
        only_y = len(set(y[C.ID_COL]) - set(x[C.ID_COL]))
        m = x[[C.ID_COL] + C.TANK_COLS].merge(y[[C.ID_COL] + C.OUTPUT_COLS], on=C.ID_COL, how="inner")
        parts.append(m)
        log["files"][pi.name] = {"input_md5": md5(pi), "output_md5": md5(po), "rows_in": len(x),
                                 "rows_out": len(y), "only_in_input": only_x, "only_in_output": only_y}
        if only_x or only_y:
            print(f"  [주의] {pi.name}: 입력에만 {only_x}개, 결과에만 {only_y}개")

    df = pd.concat(parts, ignore_index=True)
    for c in C.TANK_COLS + C.OUTPUT_COLS:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    bad = ~np.isfinite(df[C.TANK_COLS + C.OUTPUT_COLS].to_numpy(float)).all(1)
    df = df[~bad].reset_index(drop=True)

    tok = df[C.ID_COL].str.split("_", expand=True)
    df.insert(1, "design", design)
    df.insert(2, "rep", tok[1].str[1:].astype(int))
    df.insert(3, "order", tok[2].astype(int))
    df = df.sort_values(["rep", "order"]).reset_index(drop=True)

    C.DATASET_DIR.mkdir(parents=True, exist_ok=True)
    out = C.DATASET_DIR / f"{name}.csv"
    df.to_csv(out, index=False)
    log.update(created=datetime.now().isoformat(timespec="seconds"), rows=len(df),
               dropped_nan_inf=int(bad.sum()), reps=int(df["rep"].nunique()), md5=md5(out))
    (C.DATASET_DIR / f"{name}_build.json").write_text(json.dumps(log, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"{name:14s} {len(df):,}행 (제거 {int(bad.sum())}) -> {out.relative_to(C.ROOT)}")
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*", default=list(C.DATASETS), choices=list(C.DATASETS))
    for name in ap.parse_args().only:
        collect(name)


if __name__ == "__main__":
    main()
