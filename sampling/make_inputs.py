"""1단계: Toy LC 입력 CSV 생성 -> sampling/toylc_inputs/

    python -m sampling.make_inputs                 # config.DATASETS 전부
    python -m sampling.make_inputs --only test_random pilot_random

생성 파일 (100,000행 넘으면 _partNN 으로 나눔):
    pilot_random.csv              10 반복 x 10,000  (예비실험: Random + LightGBM)
    train_sobol_part01~03.csv     30 반복 x 10,000  (본실험 학습 풀, 반복마다 다른 scramble)
    test_random.csv               2,000             (공통 테스트셋)
    manifest.json                 시드·행 수·파일 md5·균일성 지표 기록

scenario_id 형식: <RND|SOB|TST>_r<반복>_<순서>  예) SOB_r07_00042
예산 n 의 학습 데이터 = 해당 반복에서 순서 < n 인 행 (앞에서부터 n개).
"""
import argparse
import json
from datetime import datetime

import numpy as np
import scipy

from common import config as C
from common.io import md5, to_toylc_frame, write_chunks
from sampling.samplers import PREFIX, SAMPLERS, uniformity


def build(name):
    design, reps, rows = C.DATASETS[name]
    frames, info = [], {"design": design, "reps": reps, "rows_per_rep": rows, "seeds": []}
    for r in range(reps):
        seed = C.pool_seed(design, r)
        X = SAMPLERS[design](rows, seed)
        frames.append(to_toylc_frame(X, [f"{PREFIX[design]}_r{r:02d}_{i:05d}" for i in range(rows)]))
        info["seeds"].append(seed)
        if r == 0:
            info["uniformity_rep0_first1024"] = uniformity(X)
    import pandas as pd
    df = pd.concat(frames, ignore_index=True)
    paths = write_chunks(df, name)
    info["files"] = {p.name: {"rows": int(min(C.TOYLC_MAX_ROWS, len(df) - k * C.TOYLC_MAX_ROWS)), "md5": md5(p)}
                     for k, p in enumerate(paths)}
    print(f"{name:14s} {design:6s} {reps:2d} x {rows:,} = {len(df):,}행 -> {[p.name for p in paths]}")
    return info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*", default=list(C.DATASETS), choices=list(C.DATASETS))
    a = ap.parse_args()

    mpath = C.TOYLC_IN_DIR / "manifest.json"
    manifest = json.loads(mpath.read_text()) if mpath.exists() else {"datasets": {}}
    for name in a.only:
        manifest["datasets"][name] = build(name)
    manifest.update(created=datetime.now().isoformat(timespec="seconds"),
                    input_space="59 tanks, each 0~100 % PCT, independent (guideline 3.1)",
                    versions={"numpy": np.__version__, "scipy": scipy.__version__})
    mpath.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n균일성 (반복 0, 앞 1,024개; d1·cd2_2d 작을수록 균일 / min_dist 클수록 고름)")
    for k, v in manifest["datasets"].items():
        u = v.get("uniformity_rep0_first1024", {})
        print(f"  {k:14s} " + "  ".join(f"{m}={u.get(m, float('nan')):.5f}" for m in ["d1", "cd2_2d", "min_dist"]))
    print(f"\n다음: toylc_inputs/ 의 CSV를 하나씩 Toy LC data/ 폴더에 넣고 실행 ->"
          f" 생성된 *_calculated.csv 를 {C.TOYLC_OUT_DIR.relative_to(C.ROOT)}/ 로 복사 -> python -m sampling.collect")


if __name__ == "__main__":
    main()
